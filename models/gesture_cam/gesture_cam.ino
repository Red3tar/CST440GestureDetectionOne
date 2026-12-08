// gesture_cam.ino
// Board: Arduino Nano 33 BLE  |  Camera: ArduCAM OV2640 (SPI)  |  Model: gesture_model_int8 (landmark sequence + distance features, 6 classes)
//
// Keep gesture_model.h in the same folder as this file.
// Libraries: ArduCAM (memorysaver.h set to OV2640_MINI_2MP), Chirale_TensorFlowLite.
// Wiring: MOSI D11, MISO D12, SCK D13, CS D10, SDA A4, SCL A5, VCC 3.3V, GND GND
//
// How it works: the Nano cannot run MediaPipe, so
//   Nano -> PC : camera frame (CAM_RES x CAM_RES RGB565) + latest gesture result
//   PC         : runs MediaPipe Hands, builds a 30-frame landmark window
//   PC -> Nano : 'L' + 30*21*3 float32 (raw landmarks, little-endian)
//   Nano       : normalises + adds the 6 distance features (same as preprocess.py), runs the int8 model
//   PC         : when the result is PENCIL, tracks the pen tip (thumb/index pinch) and draws its trail
// Run gesture_bridge.py on the PC (close the Serial Monitor first).

// ---- TFLite first (before ArduCAM, to avoid macro clashes) ----
#include <Chirale_TensorFlowLite.h>
#include <tensorflow/lite/micro/micro_mutable_op_resolver.h>
#include <tensorflow/lite/micro/micro_interpreter.h>
#include <tensorflow/lite/schema/schema_generated.h>

#include <Wire.h>
#include <SPI.h>
#include <ArduCAM.h>
#include "memorysaver.h"
#include "gesture_model.h"

// ======================= SETTINGS =======================
const int CS_PIN = 10;
const int CAM_RES = 64;          // streamed frame is CAM_RES x CAM_RES. Must match CAMERA_RES in gesture_bridge.py
                                 // and the value the model was trained with (app.js CAMERA_RES = 64).
bool burstDummy = true;          // same decode switches as face_cam.ino ('d' / 's' over Serial)
bool swapBytes  = false;
constexpr int kArenaSize = 24 * 1024;   // raise if AllocateTensors() fails
// ========================================================

// Must match config.py
constexpr int SEQ_LEN = 30;
constexpr int NUM_LANDMARKS = 21;
constexpr int NUM_RAW = NUM_LANDMARKS * 3;        // 63 landmark values per frame
constexpr int WRIST = 0;
constexpr int MIDDLE_MCP = 9;
// Distance features appended to every frame (FEATURE_PAIRS in config.py, same order)
constexpr int NUM_PAIRS = 6;
const uint8_t FEATURE_PAIRS[NUM_PAIRS][2] = {{4, 8}, {8, 0}, {12, 0}, {16, 0}, {20, 0}, {4, 20}};
constexpr int NUM_FEATURES = NUM_RAW + NUM_PAIRS; // 69 values per frame fed to the model
constexpr int NUM_CLASSES = 6;                    // IDLE_OPEN, THUMBS_UP, PENCIL, ASL_U, ASL_Y, ASL_F

const int SRC_W = 320;   // OV2640 QVGA RGB565
const int SRC_H = 240;
const int CROP_X = (SRC_W - SRC_H) / 2;           // centre 240x240 square, averaged down to CAM_RES

ArduCAM myCAM(OV2640, CS_PIN);

alignas(16) static uint8_t tensor_arena[kArenaSize];
tflite::MicroInterpreter* interpreter = nullptr;
TfLiteTensor* input_t = nullptr;
TfLiteTensor* output_t = nullptr;

uint16_t colorImg[CAM_RES * CAM_RES];
uint8_t rowbuf[SRC_W * 2];
static uint32_t accR[CAM_RES], accG[CAM_RES], accB[CAM_RES], accN[CAM_RES];

static float seq[SEQ_LEN][NUM_RAW];               // landmark window from the PC (~7.5 KB)
static float feat[SEQ_LEN][NUM_FEATURES];         // normalised window + distance features (~8.3 KB)
uint8_t lastBest = 255;                           // 255 = no result yet
uint8_t lastProb[NUM_CLASSES] = {0};

void fatal(const char* msg) {
  while (true) {
    Serial.println(msg);
    delay(1000);
  }
}

static void flushRow(int oy) {
  for (int ox = 0; ox < CAM_RES; ox++) {
    uint32_t n = accN[ox] ? accN[ox] : 1;
    int r = accR[ox] / n, g = accG[ox] / n, b = accB[ox] / n;
    colorImg[oy * CAM_RES + ox] = ((r >> 3) << 11) | ((g >> 2) << 5) | (b >> 3);
    accR[ox] = accG[ox] = accB[ox] = accN[ox] = 0;
  }
}

// Captures one frame and averages it down to CAM_RES x CAM_RES into colorImg.
bool captureFrame() {
  myCAM.flush_fifo();
  myCAM.clear_fifo_flag();
  myCAM.start_capture();

  uint32_t t0 = millis();
  while (!myCAM.get_bit(ARDUCHIP_TRIG, CAP_DONE_MASK)) {
    if (millis() - t0 > 3000) return false;
  }

  uint32_t len = myCAM.read_fifo_length();
  if (len < (uint32_t)SRC_W * SRC_H * 2) return false;

  SPI.beginTransaction(SPISettings(8000000, MSBFIRST, SPI_MODE0));
  myCAM.CS_LOW();
  myCAM.set_fifo_burst();
  if (burstDummy) SPI.transfer(0xFF);

  int cur_oy = 0;
  for (int y = 0; y < SRC_H; y++) {
    memset(rowbuf, 0, sizeof(rowbuf));
    SPI.transfer(rowbuf, sizeof(rowbuf));

    int oy = (y * CAM_RES) / SRC_H;
    if (oy != cur_oy) { flushRow(cur_oy); cur_oy = oy; }

    for (int x = 0; x < SRC_H; x++) {
      int sx = CROP_X + x;
      uint16_t p = swapBytes
          ? (uint16_t)((rowbuf[sx * 2 + 1] << 8) | rowbuf[sx * 2])
          : (uint16_t)((rowbuf[sx * 2] << 8) | rowbuf[sx * 2 + 1]);
      int ox = (x * CAM_RES) / SRC_H;
      accR[ox] += ((p >> 11) & 0x1F) << 3;
      accG[ox] += ((p >> 5) & 0x3F) << 2;
      accB[ox] += (p & 0x1F) << 3;
      accN[ox]++;
    }
  }
  flushRow(cur_oy);

  myCAM.CS_HIGH();
  SPI.endTransaction();
  myCAM.clear_fifo_flag();
  return true;
}

// Same as preprocess.normalize_sequence: wrist -> origin, divide by wrist->middle-knuckle distance,
// then append the FEATURE_PAIRS distances. Writes feat[][].
static void normalizeSequence() {
  for (int t = 0; t < SEQ_LEN; t++) {
    float* f = seq[t];
    float wx = f[WRIST * 3], wy = f[WRIST * 3 + 1], wz = f[WRIST * 3 + 2];
    for (int i = 0; i < NUM_LANDMARKS; i++) {
      f[i * 3] -= wx;
      f[i * 3 + 1] -= wy;
      f[i * 3 + 2] -= wz;
    }
    float dx = f[MIDDLE_MCP * 3], dy = f[MIDDLE_MCP * 3 + 1];
    float scale = sqrtf(dx * dx + dy * dy);
    if (scale < 1e-6f) scale = 1e-6f;
    for (int i = 0; i < NUM_RAW; i++) {
      f[i] /= scale;
      feat[t][i] = f[i];
    }
    for (int k = 0; k < NUM_PAIRS; k++) {
      const float* a = &f[FEATURE_PAIRS[k][0] * 3];
      const float* b = &f[FEATURE_PAIRS[k][1] * 3];
      float dx = a[0] - b[0], dy = a[1] - b[1], dz = a[2] - b[2];
      feat[t][NUM_RAW + k] = sqrtf(dx * dx + dy * dy + dz * dz);
    }
  }
}

// Reads a landmark window from the PC (right after the 'L' byte) and classifies it.
static void receiveAndClassify() {
  size_t n = Serial.readBytes((char*)seq, sizeof(seq));
  if (n != sizeof(seq)) return;                    // incomplete window: ignore it

  normalizeSequence();

  // train_model.py does not force int8 inputs, so the model takes float32 (it quantizes internally).
  // An int8-input model is handled too.
  if (input_t->type == kTfLiteFloat32) {
    memcpy(input_t->data.f, feat, sizeof(feat));
  } else {
    const float inScale = input_t->params.scale;
    const int inZero = input_t->params.zero_point;
    int8_t* in = input_t->data.int8;
    for (int t = 0; t < SEQ_LEN; t++) {
      for (int i = 0; i < NUM_FEATURES; i++) {
        int q = (int)roundf(feat[t][i] / inScale) + inZero;
        in[t * NUM_FEATURES + i] = (int8_t)constrain(q, -128, 127);
      }
    }
  }

  if (interpreter->Invoke() != kTfLiteOk) return;

  int best = 0;
  for (int i = 0; i < NUM_CLASSES; i++) {
    float p = (output_t->type == kTfLiteFloat32)
        ? output_t->data.f[i]
        : (output_t->data.int8[i] - output_t->params.zero_point) * output_t->params.scale;
    int v = (int)roundf(p * 255.0f);
    lastProb[i] = (uint8_t)constrain(v, 0, 255);
    if (lastProb[i] > lastProb[best]) best = i;
  }
  lastBest = (uint8_t)best;
}

void setup() {
  pinMode(LED_BUILTIN, OUTPUT);
  Serial.begin(115200);
  uint32_t t0 = millis();
  while (!Serial && millis() - t0 < 3000) { }
  Serial.setTimeout(2000);

  // ---- Camera (same init as face_cam.ino) ----
  pinMode(CS_PIN, OUTPUT);
  digitalWrite(CS_PIN, HIGH);
  Wire.begin();
  SPI.begin();

  myCAM.write_reg(0x07, 0x80);
  delay(100);
  myCAM.write_reg(0x07, 0x00);
  delay(100);

  myCAM.write_reg(ARDUCHIP_TEST1, 0x55);
  if (myCAM.read_reg(ARDUCHIP_TEST1) != 0x55) fatal("ERROR: camera SPI failed");

  uint8_t vid = 0, pid = 0;
  myCAM.wrSensorReg8_8(0xff, 0x01);
  myCAM.rdSensorReg8_8(OV2640_CHIPID_HIGH, &vid);
  myCAM.rdSensorReg8_8(OV2640_CHIPID_LOW, &pid);
  if (vid != 0x26 || (pid != 0x41 && pid != 0x42)) fatal("ERROR: OV2640 not detected");

  myCAM.set_format(BMP);
  myCAM.InitCAM();
  myCAM.write_reg(ARDUCHIP_TIM, 0x02);   // VSYNC active high
  delay(1000);                           // let auto-exposure settle

  // ---- Model ----
  const tflite::Model* model = tflite::GetModel(gesture_model);
  if (model->version() != TFLITE_SCHEMA_VERSION) fatal("ERROR: model schema mismatch");

  static tflite::MicroMutableOpResolver<10> resolver;
  resolver.AddQuantize();
  resolver.AddDequantize();
  resolver.AddConv2D();
  resolver.AddMaxPool2D();
  resolver.AddMean();
  resolver.AddFullyConnected();
  resolver.AddReshape();
  resolver.AddExpandDims();
  resolver.AddSqueeze();
  resolver.AddSoftmax();

  static tflite::MicroInterpreter static_interpreter(model, resolver, tensor_arena, kArenaSize);
  interpreter = &static_interpreter;

  if (interpreter->AllocateTensors() != kTfLiteOk)
    fatal("ERROR: AllocateTensors failed (arena too small, or a layer type is missing)");

  input_t = interpreter->input(0);
  output_t = interpreter->output(0);
  int inElems = input_t->bytes / (input_t->type == kTfLiteFloat32 ? 4 : 1);
  int outElems = output_t->bytes / (output_t->type == kTfLiteFloat32 ? 4 : 1);
  if ((input_t->type != kTfLiteFloat32 && input_t->type != kTfLiteInt8) || inElems != SEQ_LEN * NUM_FEATURES)
    fatal("ERROR: unexpected model input");
  if ((output_t->type != kTfLiteFloat32 && output_t->type != kTfLiteInt8) || outElems != NUM_CLASSES)
    fatal("ERROR: unexpected model output size");

  for (int i = 0; i < 3; i++) captureFrame();   // throw away the first frames while exposure settles
}

void loop() {
  while (Serial.available()) {
    char c = Serial.read();
    if (c == 'd') burstDummy = !burstDummy;
    else if (c == 's') swapBytes = !swapBytes;
    else if (c == 'L') receiveAndClassify();
  }

  if (!captureFrame()) { delay(100); return; }

  // Packet: AA 55 AA 55 | best | flags | NUM_CLASSES x prob (0-255) | frame RGB565 (low byte first)
  const uint8_t hdr[4] = {0xAA, 0x55, 0xAA, 0x55};
  Serial.write(hdr, 4);
  Serial.write(lastBest);
  Serial.write((uint8_t)((burstDummy ? 1 : 0) | (swapBytes ? 2 : 0)));
  Serial.write(lastProb, NUM_CLASSES);
  Serial.write((uint8_t*)colorImg, CAM_RES * CAM_RES * 2);
}

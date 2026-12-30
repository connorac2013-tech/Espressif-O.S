// Espressif O.S USB dongle: turns an ESP32-C6 (or C3 / S3) into a Wi-Fi + Bluetooth adapter for the P4.
// Plug its native USB port into the P4's USB-A port. Arduino IDE: enable "USB CDC On Boot".
// The P4 can flash this itself: Device Manager / Dongle page > choose the chip > Flash.
//
// RGB LED: blue = sending (up), green = receiving (down) - both set on the P4 under "Dongle LEDs".
//          red = cannot communicate with the P4 (fixed, cannot be changed).
#include <Arduino.h>
#include <esp_wifi.h>
#include <esp_event.h>
#include <esp_mac.h>
#include <BLEDevice.h>
#include <BLEScan.h>
#include <Preferences.h>
#include "esp_private/wifi.h"

#define DONGLE_VERSION "1.0.3"
#if CONFIG_IDF_TARGET_ESP32C6
#define CHIP_ID 13
#elif CONFIG_IDF_TARGET_ESP32C3
#define CHIP_ID 5
#elif CONFIG_IDF_TARGET_ESP32S3
#define CHIP_ID 9
#else
#define CHIP_ID 0
#endif
#ifndef RGB_BUILTIN
#define RGB_BUILTIN 8
#endif

// Frame on the wire: A5 5A type lenLo lenHi payload sum   (sum = type + lenLo + lenHi + payload bytes)
enum { H_HELLO = 1, H_LEDS = 2, H_SCAN = 3, H_CONNECT = 4, H_DISCONNECT = 5, H_TX = 6, H_BLE = 7 };
enum { D_HELLO = 0x81, D_SCAN = 0x83, D_STATE = 0x84, D_RX = 0x86, D_BLE = 0x87, D_SYS = 0x88 };
#define MAX_PAYLOAD 1600

struct Pkt { uint16_t len; uint8_t *data; };
static QueueHandle_t rxQ;
static volatile bool linked = false, stateDirty = true, scanDone = false, bleDone = false;
static bool joining = false, wantLink = false, bleUp = false;
static uint32_t lastHost = 0, lastJoin = 0;
static uint8_t upC[3] = { 0, 0, 255 }, downC[3] = { 0, 255, 0 };
static uint8_t ledBright = 40, ledOn = 1;
// Some boards wire the RGB LED red-first instead of green-first (the ESP32-C6 boards this was tested on do).
// The order is kept in flash so the error colour is right even before the P4 has been heard from.
#define ORDER_DEFAULT (CHIP_ID == 13 ? 1 : 0)
static uint8_t ledSwap = ORDER_DEFAULT;
static Preferences store;
static uint32_t upUntil = 0, downUntil = 0;
static String bleList;
static int bleSeen = 0;

static void sendFrame(uint8_t type, const uint8_t *p, uint16_t n) {
  uint8_t h[5] = { 0xA5, 0x5A, type, (uint8_t)n, (uint8_t)(n >> 8) };
  uint8_t sum = type + h[3] + h[4];
  for (int i = 0; i < n; i++) sum += p[i];
  Serial.write(h, 5);
  if (n) Serial.write(p, n);
  Serial.write(&sum, 1);
}

// ---- Wi-Fi: raw Ethernet frames both ways, the P4 runs the IP stack --------------------------
static esp_err_t wifiRx(void *buf, uint16_t len, void *eb) {
  if (len <= MAX_PAYLOAD) {
    Pkt k = { len, (uint8_t *)malloc(len) };
    if (k.data) { memcpy(k.data, buf, len); if (xQueueSend(rxQ, &k, 0) != pdTRUE) free(k.data); }
  }
  esp_wifi_internal_free_rx_buffer(eb);
  return ESP_OK;
}
static void wifiEvent(void *, esp_event_base_t, int32_t id, void *) {
  if (id == WIFI_EVENT_STA_CONNECTED) { esp_wifi_internal_reg_rxcb(WIFI_IF_STA, wifiRx); linked = true; joining = false; stateDirty = true; }
  else if (id == WIFI_EVENT_STA_DISCONNECTED) { esp_wifi_internal_reg_rxcb(WIFI_IF_STA, NULL); linked = false; joining = false; stateDirty = true; }
  else if (id == WIFI_EVENT_SCAN_DONE) scanDone = true;
}
static void wifiStart() {
  esp_event_loop_create_default();
  esp_event_handler_register(WIFI_EVENT, ESP_EVENT_ANY_ID, wifiEvent, NULL);
  wifi_init_config_t cfg = WIFI_INIT_CONFIG_DEFAULT();
  esp_wifi_init(&cfg);
  esp_wifi_set_storage(WIFI_STORAGE_RAM);
  esp_wifi_set_mode(WIFI_MODE_STA);
  esp_wifi_start();
  esp_wifi_set_ps(WIFI_PS_NONE);
}
static void join(const char *ssid, const char *pass) {
  wifi_config_t c = {};
  strlcpy((char *)c.sta.ssid, ssid, sizeof(c.sta.ssid));
  strlcpy((char *)c.sta.password, pass, sizeof(c.sta.password));
  c.sta.scan_method = WIFI_ALL_CHANNEL_SCAN;
  c.sta.sort_method = WIFI_CONNECT_AP_BY_SIGNAL;
  esp_wifi_disconnect();
  esp_wifi_set_config(WIFI_IF_STA, &c);
  wantLink = true; joining = true; lastJoin = millis();
  esp_wifi_connect();
}
static void sendState() {
  uint8_t p[3 + 33] = { 0 };
  int n = 3;
  wifi_ap_record_t ap;
  if (linked && esp_wifi_sta_get_ap_info(&ap) == ESP_OK) {
    p[0] = 1; p[1] = (uint8_t)ap.rssi; p[2] = ap.primary;
    size_t l = strnlen((const char *)ap.ssid, 32);
    memcpy(p + 3, ap.ssid, l); n += l;
  }
  sendFrame(D_STATE, p, n);
}
static void sendScan() {
  uint16_t n = 24;
  static wifi_ap_record_t ap[24];
  if (esp_wifi_scan_get_ap_records(&n, ap) != ESP_OK) n = 0;
  String o;
  for (int i = 0; i < n && o.length() < MAX_PAYLOAD - 60; i++) {
    String s((const char *)ap[i].ssid);
    if (!s.length()) continue;
    s.replace("\t", " "); s.replace("\n", " ");
    o += s + "\t" + String(ap[i].rssi) + "\t" + String(ap[i].primary) + "\t" + (ap[i].authmode == WIFI_AUTH_OPEN ? "0" : "1") + "\n";
  }
  sendFrame(D_SCAN, (const uint8_t *)o.c_str(), o.length());
}

// ---- Bluetooth: a scan for nearby devices ------------------------------------------------------
class BleFound : public BLEAdvertisedDeviceCallbacks {
  void onResult(BLEAdvertisedDevice d) override {
    if (bleSeen >= 30 || bleList.length() > MAX_PAYLOAD - 80) return;
    String a = d.getAddress().toString().c_str();
    if (bleList.indexOf(a) >= 0) return;
    String n = d.haveName() ? String(d.getName().c_str()) : String("");
    n.replace("\t", " "); n.replace("\n", " ");
    bleList += a + "\t" + String(d.getRSSI()) + "\t" + n.substring(0, 32) + "\n";
    bleSeen++;
  }
};
static void bleFinished(BLEScanResults) { bleDone = true; }
static void bleScan(int seconds) {
  if (!bleUp) {
    esp_wifi_set_ps(WIFI_PS_MIN_MODEM); // Wi-Fi and Bluetooth share the radio
    BLEDevice::init("Espressif dongle");
    BLEDevice::getScan()->setAdvertisedDeviceCallbacks(new BleFound());
    bleUp = true;
  }
  bleList = ""; bleSeen = 0;
  BLEScan *s = BLEDevice::getScan();
  s->clearResults();
  s->setActiveScan(true);
  s->setInterval(100);
  s->setWindow(60);
  s->start(constrain(seconds, 1, 10), bleFinished, false);
}

// ---- Commands from the P4 ----------------------------------------------------------------------
static void handle(uint8_t type, uint8_t *p, int n) {
  lastHost = millis() | 1;
  switch (type) {
    case H_HELLO: {
      uint8_t r[8 + 16] = { 1, CHIP_ID };
      esp_read_mac(r + 2, ESP_MAC_WIFI_STA);
      memcpy(r + 8, DONGLE_VERSION, strlen(DONGLE_VERSION));
      sendFrame(D_HELLO, r, 8 + strlen(DONGLE_VERSION));
      stateDirty = true;
      break;
    }
    case H_LEDS:
      if (n >= 8) { memcpy(upC, p, 3); memcpy(downC, p + 3, 3); ledBright = p[6]; ledOn = p[7]; }
      if (n >= 9) {
        uint8_t w = p[8] > 1 ? ORDER_DEFAULT : p[8];
        if (w != ledSwap) { ledSwap = w; store.putUChar("swap", w); }
      }
      break;
    case H_SCAN:
      if (esp_wifi_scan_start(NULL, false) != ESP_OK) sendFrame(D_SCAN, NULL, 0);
      break;
    case H_CONNECT: {
      p[n] = 0;
      const char *ssid = (const char *)p;
      size_t l = strlen(ssid);
      join(ssid, l + 1 < (size_t)n ? ssid + l + 1 : "");
      break;
    }
    case H_DISCONNECT:
      wantLink = false;
      esp_wifi_disconnect();
      break;
    case H_TX:
      if (linked && n > 0) { esp_wifi_internal_tx(WIFI_IF_STA, p, n); upUntil = millis() + 40; }
      break;
    case H_BLE:
      bleScan(n ? p[0] : 4);
      break;
  }
}
static void readHost() {
  static uint8_t buf[MAX_PAYLOAD + 2], state = 0, type = 0, sum = 0;
  static uint16_t len = 0, got = 0;
  int budget = 8192;
  while (budget-- > 0 && Serial.available()) {
    uint8_t c = Serial.read();
    switch (state) {
      case 0: state = c == 0xA5 ? 1 : 0; break;
      case 1: state = c == 0x5A ? 2 : c == 0xA5 ? 1 : 0; break;
      case 2: type = c; sum = c; state = 3; break;
      case 3: len = c; sum += c; state = 4; break;
      case 4: len |= c << 8; sum += c; got = 0; state = len > MAX_PAYLOAD ? 0 : len ? 5 : 6; break;
      case 5: buf[got++] = c; sum += c; if (got == len) state = 6; break;
      default: if (c == sum) handle(type, buf, len); state = 0; break;
    }
  }
}

// ---- Chip temperature and CPU load, for Task Manager on the P4 ----------------------------------
static void sendSys() {
  static uint32_t lastAt = 0, lastIdle[2] = { 0, 0 };
  uint32_t now = (uint32_t)esp_timer_get_time(), span = now - lastAt;
  if (span < 2000000) return;
  lastAt = now;
  uint8_t p[4] = { (uint8_t)(int8_t)constrain((int)lroundf(temperatureRead()), -40, 125), portNUM_PROCESSORS, 0, 0 };
  for (int i = 0; i < portNUM_PROCESSORS && i < 2; i++) {
    uint32_t idle = ulTaskGetIdleRunTimeCounterForCore(i); // microseconds spent idle
    int busy = 100 - (int)((uint64_t)(idle - lastIdle[i]) * 100 / span);
    lastIdle[i] = idle;
    p[2 + i] = constrain(busy, 0, 100);
  }
  if (lastHost && millis() - lastHost < 5000) sendFrame(D_SYS, p, sizeof(p));
}

// ---- LED ---------------------------------------------------------------------------------------
static void led() {
  static uint32_t shown = 0xFFFFFFFF;
  static uint32_t last = 0;
  if (millis() - last < 15) return;
  last = millis();
  uint8_t r = 0, g = 0, b = 0;
  if (!lastHost || millis() - lastHost > 5000) r = 40; // error: no contact with the P4 (always red)
  else if (ledOn) {
    bool up = (int32_t)(upUntil - millis()) > 0, down = (int32_t)(downUntil - millis()) > 0;
    if (up && down) { if ((millis() / 60) & 1) up = false; else down = false; }
    const uint8_t *c = up ? upC : down ? downC : NULL;
    if (c) { r = c[0] * ledBright / 255; g = c[1] * ledBright / 255; b = c[2] * ledBright / 255; }
  }
  uint32_t v = ((uint32_t)r << 16) | (g << 8) | b;
  v |= (uint32_t)ledSwap << 24;
  if (v != shown) { shown = v; rgbLedWrite(RGB_BUILTIN, ledSwap ? g : r, ledSwap ? r : g, b); }
}

void setup() {
  Serial.setRxBufferSize(16384);
  Serial.setTxBufferSize(8192);
  Serial.begin(921600);
  Serial.setTxTimeoutMs(50);
  rxQ = xQueueCreate(32, sizeof(Pkt));
  wifiStart();
  store.begin("dongle");
  ledSwap = store.getUChar("swap", ORDER_DEFAULT);
}

void loop() {
  readHost();
  Pkt k;
  for (int i = 0; i < 8 && xQueueReceive(rxQ, &k, 0) == pdTRUE; i++) {
    sendFrame(D_RX, k.data, k.len);
    free(k.data);
    downUntil = millis() + 40;
  }
  if (scanDone) { scanDone = false; sendScan(); }
  if (bleDone) { bleDone = false; sendFrame(D_BLE, (const uint8_t *)bleList.c_str(), bleList.length()); }
  if (stateDirty) { stateDirty = false; sendState(); }
  if (wantLink && !linked && !joining && millis() - lastJoin > 8000) { joining = true; lastJoin = millis(); esp_wifi_connect(); }
  if (joining && millis() - lastJoin > 15000) joining = false;
  // A lost "disconnected" event must not leave the link looking up for good: ask the radio itself.
  static uint32_t lastCheck = 0;
  if (linked && millis() - lastCheck > 5000) {
    lastCheck = millis();
    wifi_ap_record_t now;
    if (esp_wifi_sta_get_ap_info(&now) != ESP_OK) { esp_wifi_internal_reg_rxcb(WIFI_IF_STA, NULL); linked = false; joining = false; stateDirty = true; }
  }
  // The P4 says hello every second. If it was there and has been silent for 30 s, start over so USB comes back clean.
  if (lastHost && millis() - lastHost > 30000) ESP.restart();
  sendSys();
  led();
  delay(1);
}

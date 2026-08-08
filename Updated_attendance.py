import os
import cv2
import face_recognition
import numpy as np
import pickle
import csv
from datetime import datetime
from time import sleep
import RPi.GPIO as GPIO
from RPLCD.gpio import CharLCD

os.environ["OPENCV_LOG_LEVEL"] = "ERROR"
os.environ["GST_DEBUG"] = "0"

# ─────────────────────────────────────────
#  PIN CONFIGURATION
# ─────────────────────────────────────────
BUZZER_PIN = 26
LCD_RS     = 25
LCD_E      = 24
LCD_DATA   = [23, 17, 18, 22]

# ─────────────────────────────────────────
#  GPIO / PERIPHERAL SETUP
# ─────────────────────────────────────────
lcd = None
def setup_hardware():
    global lcd

    GPIO.setmode(GPIO.BCM)
    GPIO.setwarnings(False)
    GPIO.setup(BUZZER_PIN, GPIO.OUT, initial=GPIO.LOW)

    lcd = CharLCD(
        cols=16,
        rows=2,
        pin_rs=LCD_RS,
        pin_e=LCD_E,
        pins_data=LCD_DATA,
        numbering_mode=GPIO.BCM
    )
# ─────────────────────────────────────────
#  PATHS
# ─────────────────────────────────────────
BASE_DIR       = os.path.dirname(os.path.abspath(__file__))
ENCODINGS_FILE = os.path.join(BASE_DIR, "encodings.pkl")
ATTENDANCE_DIR = os.path.join(BASE_DIR, "attendance_logs")
os.makedirs(ATTENDANCE_DIR, exist_ok=True)

# ─────────────────────────────────────────
#  HELPERS
# ─────────────────────────────────────────

def buzzer_beep(times=1, duration=0.15, gap=0.1):
    for _ in range(times):
        GPIO.output(BUZZER_PIN, GPIO.HIGH)
        sleep(duration)
        GPIO.output(BUZZER_PIN, GPIO.LOW)
        if times > 1:
            sleep(gap)

def lcd_display(line1, line2=""):
    if lcd is None:
        return
    lcd.clear()
    lcd.write_string(line1[:16])
    if line2:
        lcd.cursor_pos = (1, 0)
        lcd.write_string(line2[:16])


def get_today_log_path():
    return os.path.join(ATTENDANCE_DIR,
                        "attendance_{}.csv".format(datetime.now().strftime("%Y-%m-%d")))

def load_encodings():

    if not os.path.exists(ENCODINGS_FILE):
        print("[ERROR] encodings.pkl not found. Run register_faces.py first.")
        lcd_display("No face data!", "Run register.py")
        sleep(3)
        return [], []
    try:
        with open(ENCODINGS_FILE, "rb") as f:
            data = pickle.load(f)

        if not isinstance(data, dict):
            raise ValueError("Invalid encoding file format.")

        known_encodings = data.get("encodings", [])
        known_names = data.get("names", [])

        if not isinstance(known_encodings, list) or not isinstance(known_names, list):
            raise ValueError("Invalid encodings or names format.")

        if len(known_encodings) != len(known_names):
            raise ValueError("Encodings and names count do not match.")

        print(
            "[INFO] Loaded {} registered face(s): {}".format(
                len(known_names),
                known_names
            )
        )

        return known_encodings, known_names

    except (pickle.PickleError, EOFError, ValueError, OSError) as e:
        print(f"[ERROR] Could not load encodings: {e}")
        lcd_display("Face data error", "Check encodings")
        sleep(3)
        return [], []


def mark_attendance(name):
    log_path = get_today_log_path()
    already_marked = set()

    if os.path.exists(log_path):
        with open(log_path, "r", newline="") as f:
            reader = csv.reader(f)
            next(reader, None)

            already_marked = {
                row[0]
                for row in reader
                if row
            }
    if name in already_marked:
        return False
    with open(log_path, "a", newline="") as f:
        writer = csv.writer(f)
        if os.path.getsize(log_path) == 0:
            writer.writerow(["Name", "Date", "Time"])
        now = datetime.now()
        writer.writerow([name, now.strftime("%Y-%m-%d"), now.strftime("%H:%M:%S")])
    return True

def scan_face(cap, known_encodings, known_names):
    lcd_display("Look at camera", "Scanning...")
    print("[INFO] Scanning... (10 sec timeout)")
    start = datetime.now().timestamp()
    camera_failures = 0
    while datetime.now().timestamp() - start < 10:
        ret, frame = cap.read()

        if not ret:
            camera_failures += 1
            print("[WARN] Failed to read frame from camera.")

            if camera_failures >= 10:
                print("[ERROR] Camera is not responding.")
                return "CameraError"

            sleep(0.1)
            continue
        camera_failures = 0        

        small = cv2.resize(frame, (0, 0), fx=0.5, fy=0.5)
        rgb   = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        locs  = face_recognition.face_locations(rgb)
        encs  = face_recognition.face_encodings(rgb, locs)
        for enc in encs:
            matches = face_recognition.compare_faces(
                known_encodings,
                enc,
                tolerance=0.50
            )

            distances = face_recognition.face_distance(
                known_encodings,
                enc
            )

            if True in matches:
                best = np.argmin(distances)

                if matches[best]:
                    return known_names[best]
    return None

# ─────────────────────────────────────────
#  MAIN
# ─────────────────────────────────────────

def run_attendance():
    setup_hardware()

    known_encodings, known_names = load_encodings()
    if not known_encodings:
        return

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    sleep(2)

    if not cap.isOpened():
        lcd_display("Camera Error!", "Check USB cam")
        buzzer_beep(3, duration=0.05)
        return

    buzzer_beep(1, duration=0.1)
    lcd_display("Attendance Sys", "Ready!")
    print("\n" + "="*40)
    print("  Smart Attendance System")
    print("="*40)

    try:
        while True:
            print("\nPress  ENTER  to scan next student")
            print("Type   q  + ENTER  to quit")
            print("-"*40)
            lcd_display("ENTER=scan", "q=quit")

            user_input = input(">> ").strip().lower()

            if user_input == "q":
                break

            name = scan_face(cap, known_encodings, known_names)

            if name is None:
                print("[WARN] No face detected.")
                lcd_display("No face found", "Try again")
                buzzer_beep(3, duration=0.05, gap=0.05)

            elif name == "CameraError":
                print("[ERROR] Camera stopped responding.")
                lcd_display("Camera Error!", "Check camera")
                buzzer_beep(3, duration=0.05, gap=0.05)
                break

            elif name == "Unknown":
                print("[WARN] Unknown face.")
                lcd_display("Unknown Face", "Not registered")
                buzzer_beep(3, duration=0.05, gap=0.05)

            else:
                newly = mark_attendance(name)
                if newly:
                    print("[OK]  Marked: {}".format(name))
                    lcd_display("Welcome!", name[:16])
                    buzzer_beep(1, duration=0.2)
                else:
                    print("[INFO] Already marked: {}".format(name))
                    lcd_display("Already marked", name[:16])
                    buzzer_beep(2, duration=0.08, gap=0.08)

            sleep(2)
    finally:
        cap.release()
        lcd_display("System stopped", "Goodbye!")
        buzzer_beep(2, duration=0.1, gap=0.1)
        sleep(2)
        lcd.clear()
        GPIO.cleanup()
        print("[INFO] System shut down cleanly.")

if __name__ == "__main__":
    run_attendance()

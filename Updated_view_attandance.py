"""
view_attendance.py – Print today's or any date's attendance log.
Usage:
 python3 view_attendance.py # today
 python3 view_attendance.py 2025-07-10 # specific date
"""
import os, sys, csv
from datetime import datetime

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ATTENDANCE_DIR = os.path.join(BASE_DIR, "attendance_logs")

date_str = (sys.argv[1] if len(sys.argv) > 1 else datetime.now().strftime("%Y-%m-%d"))

try:
    datetime.strptime(date_str, "%Y-%m-%d")
except ValueError:
    print("[ERROR] Invalid date format.")
    print("        Use: YYYY-MM-DD")
    sys.exit(1)

log_path = os.path.join(ATTENDANCE_DIR,f"attendance_{date_str}.csv")

if not os.path.exists(log_path):
 print(f"No attendance log found for {date_str}")
 sys.exit(0)
print(f"\n{'='*40}")
print(f" Attendance Log – {date_str}")
print(f"{'='*40}")
print(f"{'Name':<20} {'Time'}")
print(f"{'-'*40}")
with open(log_path, "r") as f:
 reader = csv.reader(f)
 next(reader, None)
 rows = list(reader)
 for row in rows:
    if row:
        print(f"{row[0]:<20} {row[2]}")
        print(f"{'-'*40}")

print(f"Total present: {len(rows)}\n")
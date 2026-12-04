import math
import time
import threading
import statistics
import winsound
from collections import deque
import numpy as np
import cv2
import mediapipe as mp

# ===== إعدادات تقدر تغيرها =====
PREP_SECONDS = 5.0        # وقت الاستعداد بعد Space أو R (مفيش تسجيل فيه)
CAL_SECONDS = 6.0         # مدة المعايرة

EAR_RATIO = 0.35          # الحد = النسبة دي x EAR وهي مفتوحة
EAR_MIN_THRESHOLD = 0.08  # أقل حد مسموح
EAR_MAX_THRESHOLD = 0.16  # أعلى حد مسموح

YAW_LIMIT = 25.0          # درجات: أكتر من كده لفة يمين/شمال = بيبص بعيد
PITCH_DOWN_LIMIT = 20.0   # درجات: أكتر من كده نزول لتحت = راس نازلة
PITCH_SIGN = 1            # لو النزول لتحت ظهر سالب على الشاشة، خليها -1

ALERT_SECONDS = 3.0       # ثواني قفل العين قبل النعاس
HEAD_DOWN_SECONDS = 1.5   # ثواني نزول الراس قبل الإنذار
NO_FACE_SECONDS = 2.0     # ثواني اختفاء الوش قبل الإنذار
AWAY_SECONDS = 3.0        # ثواني البص بعيد قبل تنبيه "بص للطريق"
RECOVER_SECONDS = 0.7     # الوش لازم يرجع ثابت المدة دي علشان نصفّر
EYES_OPEN_SECONDS = 0.3   # العين لازم تفتح المدة دي علشان نصفّر

BEEP_FREQUENCY = 2500     # صوت إنذار النعاس
BEEP_DURATION = 400
AWAY_FREQUENCY = 1500     # صوت تنبيه الانشغال (أهدى)
AWAY_DURATION = 250
# ================================

BaseOptions = mp.tasks.BaseOptions
FaceLandmarker = mp.tasks.vision.FaceLandmarker
FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode

options = FaceLandmarkerOptions(
    base_options=BaseOptions(model_asset_path="face_landmarker.task"),
    running_mode=RunningMode.VIDEO,
    num_faces=1,
    min_face_detection_confidence=0.6,
    min_face_presence_confidence=0.6,
    min_tracking_confidence=0.6,
    output_facial_transformation_matrixes=True,
)

LEFT_EYE = [362, 385, 387, 263, 373, 380]
RIGHT_EYE = [33, 160, 158, 133, 153, 144]

alarm_busy = False


def beep_async(freq, duration):
    """يشغل بيب في خيط منفصل علشان الفيديو ما يوقفش."""
    global alarm_busy
    if alarm_busy:
        return
    alarm_busy = True

    def run():
        global alarm_busy
        try:
            winsound.Beep(freq, duration)
        except RuntimeError:
            pass
        alarm_busy = False

    threading.Thread(target=run, daemon=True).start()


def calc_ear(face, idx, w, h):
    p = [(face[i].x * w, face[i].y * h) for i in idx]
    vertical = math.dist(p[1], p[5]) + math.dist(p[2], p[4])
    horizontal = math.dist(p[0], p[3])
    return vertical / (2 * horizontal)


def fold(angle):
    """يحوّل الزاوية لمدى -90 إلى +90 (بيحل مشكلة اللفة الكاملة)."""
    return (angle + 90) % 180 - 90


def head_angles(matrix):
    """يحسب Yaw و Pitch بالدرجات من مصفوفة الراس."""
    R = np.array(matrix)[:3, :3]
    R = R / np.linalg.norm(R, axis=0)   # نشيل تأثير التكبير
    sy = math.hypot(R[0, 0], R[1, 0])
    pitch = math.degrees(math.atan2(R[2, 1], R[2, 2]))
    yaw = math.degrees(math.atan2(-R[2, 0], sy))
    return yaw, fold(pitch)


cap = cv2.VideoCapture(0)

ear_history = deque(maxlen=3)
yaw_history = deque(maxlen=3)
pitch_history = deque(maxlen=3)

# المراحل: wait (مستني Space أو R) -> prep (استعداد) -> cal (معايرة) -> run (شغال)
phase = "wait"
phase_start = 0.0

cal_start = None
cal_ears, cal_yaws, cal_pitches = [], [], []
base_ear = 0.2
base_yaw = 0.0
base_pitch = 0.0
closed_threshold = 0.12

# عدادات الوقت
closed_since = None
open_since = None
no_face_since = None
face_seen_since = None
away_since = None
head_down_since = None
last_turned = False
last_head_down = False

with FaceLandmarker.create_from_options(options) as landmarker:
    timestamp = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break

        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        timestamp += 33
        result = landmarker.detect_for_video(mp_image, timestamp)
        now = time.time()

        if phase == "prep" and now - phase_start >= PREP_SECONDS:
            phase = "cal"
            cal_start = None
            cal_ears.clear()
            cal_yaws.clear()
            cal_pitches.clear()

        have_face = bool(result.face_landmarks and
                         result.facial_transformation_matrixes)

        if have_face:
            face = result.face_landmarks[0]
            yaw_raw, pitch_raw = head_angles(
                result.facial_transformation_matrixes[0])

            raw_ear = (calc_ear(face, LEFT_EYE, w, h) +
                       calc_ear(face, RIGHT_EYE, w, h)) / 2
            ear_history.append(raw_ear)
            yaw_history.append(yaw_raw)
            pitch_history.append(pitch_raw)

            ear = sum(ear_history) / len(ear_history)
            yaw = sum(yaw_history) / len(yaw_history)
            pitch = sum(pitch_history) / len(pitch_history)

            dyaw = yaw - base_yaw
            dpitch = fold(pitch - base_pitch) * PITCH_SIGN

            for i in LEFT_EYE + RIGHT_EYE:
                x = int(face[i].x * w)
                y = int(face[i].y * h)
                cv2.circle(frame, (x, y), 2, (0, 255, 0), -1)

            if phase == "cal":
                if cal_start is None:
                    cal_start = now
                cal_ears.append(ear)
                cal_yaws.append(yaw)
                cal_pitches.append(pitch)
                if now - cal_start >= CAL_SECONDS and len(cal_ears) >= 20:
                    base_ear = statistics.median(cal_ears)
                    base_yaw = statistics.median(cal_yaws)
                    base_pitch = statistics.median(cal_pitches)
                    closed_threshold = min(
                        max(base_ear * EAR_RATIO, EAR_MIN_THRESHOLD),
                        EAR_MAX_THRESHOLD)
                    phase = "run"
                    closed_since = None
                    open_since = None
                    no_face_since = None
                    away_since = None
                    head_down_since = None
                    last_turned = False
                    last_head_down = False

            elif phase == "run":
                turned = abs(dyaw) > YAW_LIMIT
                head_down = dpitch > PITCH_DOWN_LIMIT
                last_turned = turned
                last_head_down = head_down

                if face_seen_since is None:
                    face_seen_since = now
                if now - face_seen_since >= RECOVER_SECONDS:
                    no_face_since = None

                # نزول الراس
                if head_down:
                    if head_down_since is None:
                        head_down_since = now
                else:
                    head_down_since = None

                if turned:
                    # بيبص جنب: نوقف حساب قفل العين
                    closed_since = None
                    open_since = None
                    if away_since is None:
                        away_since = now
                else:
                    away_since = None
                    if ear < closed_threshold:
                        open_since = None
                        if closed_since is None:
                            closed_since = now
                    else:
                        if open_since is None:
                            open_since = now
                        if now - open_since >= EYES_OPEN_SECONDS:
                            closed_since = None

            cv2.putText(
                frame,
                f"EAR {ear:.2f}/{closed_threshold:.2f}  "
                f"Yaw {dyaw:+.0f}  Pitch {dpitch:+.0f}",
                (30, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        else:
            face_seen_since = None
            open_since = None
            ear_history.clear()
            yaw_history.clear()
            pitch_history.clear()

            if phase == "cal":
                cal_start = None
                cal_ears.clear()
                cal_yaws.clear()
                cal_pitches.clear()
            elif phase == "run":
                if last_turned:
                    # كان لافف قبل ما يختفي: بيبص بعيد
                    if away_since is None:
                        away_since = now
                    no_face_since = None
                elif last_head_down:
                    # كان راسه نازلة قبل ما يختفي: نكمّل العد
                    no_face_since = None
                else:
                    away_since = None
                    if no_face_since is None:
                        no_face_since = now

            cv2.putText(frame, "No face", (30, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

        # الرسائل حسب المرحلة
        if phase == "wait":
            cv2.putText(frame, "Press SPACE or R to start calibration",
                        (30, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                        (0, 165, 255), 2)

        elif phase == "prep":
            remaining = max(0, PREP_SECONDS - (now - phase_start))
            cv2.putText(frame, f"Get ready... {remaining:.0f}s", (30, 120),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 165, 255), 3)
            cv2.putText(frame, "Then look straight at the road", (30, 160),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 165, 255), 2)

        elif phase == "cal":
            if cal_start is None:
                msg = "CALIBRATING: look straight at the road"
            else:
                remaining = max(0, CAL_SECONDS - (now - cal_start))
                msg = f"CALIBRATING... {remaining:.0f}s - look at the road"
            cv2.putText(frame, msg, (30, 120),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 165, 255), 2)

        else:  # run
            closed_for = (now - closed_since) if closed_since else 0
            no_face_for = (now - no_face_since) if no_face_since else 0
            away_for = (now - away_since) if away_since else 0
            head_down_for = (now - head_down_since) if head_down_since else 0

            cv2.putText(frame, f"Closed: {closed_for:.1f}s", (30, 80),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)
            cv2.putText(frame, f"Head down: {head_down_for:.1f}s", (30, 110),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)
            cv2.putText(frame, f"No face: {no_face_for:.1f}s", (30, 140),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)
            cv2.putText(frame, f"Away: {away_for:.1f}s", (30, 170),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)

            if head_down_for >= HEAD_DOWN_SECONDS or \
                    no_face_for >= NO_FACE_SECONDS:
                cv2.putText(frame, "DROWSY! HEAD DOWN", (30, 240),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 4)
                beep_async(BEEP_FREQUENCY, BEEP_DURATION)
            elif closed_for >= ALERT_SECONDS:
                cv2.putText(frame, "DROWSY!", (30, 240),
                            cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 255), 4)
                beep_async(BEEP_FREQUENCY, BEEP_DURATION)
            elif away_for >= AWAY_SECONDS:
                cv2.putText(frame, "LOOK AT THE ROAD!", (30, 240),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 165, 255), 3)
                beep_async(AWAY_FREQUENCY, AWAY_DURATION)

        cv2.putText(frame, "R / Space = restart | Esc = quit",
                    (30, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (255, 255, 255), 1)

        cv2.imshow("Drowsiness", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q") or key == 27:  # q أو Esc
            break
        if key in (32, ord("r"), ord("R")):  # Space أو R: ابدأ من جديد
            phase = "prep"
            phase_start = time.time()
            cal_start = None
            cal_ears.clear()
            cal_yaws.clear()
            cal_pitches.clear()
            ear_history.clear()
            yaw_history.clear()
            pitch_history.clear()
            closed_since = None
            open_since = None
            no_face_since = None
            face_seen_since = None
            away_since = None
            head_down_since = None
            last_turned = False
            last_head_down = False
            closed_threshold = 0.12

cap.release()
cv2.destroyAllWindows()


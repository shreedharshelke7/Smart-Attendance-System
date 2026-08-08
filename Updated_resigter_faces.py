import cv2
import face_recognition
import pickle
import os
import numpy as np


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FACES_DIR = os.path.join(BASE_DIR, "faces")
ENCODINGS_FILE = os.path.join(BASE_DIR, "encodings.pkl")

os.makedirs(FACES_DIR, exist_ok=True)


def save_encodings(known_encodings, known_names):
    """Save registered face encodings to disk."""
    with open(ENCODINGS_FILE, "wb") as f:
        pickle.dump(
            {
                "encodings": known_encodings,
                "names": known_names
            },
            f
        )

    print(
        f"\n[DONE] Saved {len(known_names)} person(s) "
        f"to {ENCODINGS_FILE}"
    )


def register_from_photos():
    known_encodings = []
    known_names = []

    people = [
        person
        for person in os.listdir(FACES_DIR)
        if os.path.isdir(os.path.join(FACES_DIR, person))
    ]

    # Prevent case-insensitive duplicate names
    unique_people = []
    seen_names = set()

    for person in people:
        normalized_name = person.strip().lower()

        if normalized_name in seen_names:
            print(f"[WARN] Duplicate folder detected: {person}, skipping.")
            continue

        seen_names.add(normalized_name)
        unique_people.append(person)

    people = unique_people

    if not people:
        print(f"[INFO] No subfolders found in {FACES_DIR}")
        print("       Create faces/<Name>/ and put at least one photo inside.")
        return

    for person_name in people:
        person_dir = os.path.join(FACES_DIR, person_name)

        images = sorted(
            [
                image
                for image in os.listdir(person_dir)
                if image.lower().endswith((".jpg", ".jpeg", ".png"))
            ]
        )

        if not images:
            print(f"[WARN] No images for {person_name}, skipping.")
            continue

        person_encodings = []

        for image_name in images:
            image_path = os.path.join(person_dir, image_name)

            try:
                image = face_recognition.load_image_file(image_path)
                encodings = face_recognition.face_encodings(image)

            except Exception as e:
                print(f"[WARN] Could not process {image_name}: {e}")
                continue

            if len(encodings) == 1:
                person_encodings.append(encodings[0])
                print(f"[OK]   Encoded {person_name} / {image_name}")

            elif len(encodings) > 1:
                print(
                    f"[WARN] Multiple faces found in {image_name}, "
                    "skipping image."
                )

            else:
                print(f"[WARN] No face found in {image_name}, skipping.")

        if person_encodings:
            average_encoding = np.mean(person_encodings, axis=0)

            known_encodings.append(average_encoding)
            known_names.append(person_name)

            print(
                f"[INFO] {person_name}: "
                f"{len(person_encodings)} image(s) averaged."
            )

    # Save only after ALL people have been processed
    if known_encodings:
        save_encodings(known_encodings, known_names)
    else:
        print("[ERROR] No valid encodings created.")

def load_encodings():
    if not os.path.exists(ENCODINGS_FILE):
        return [], []

    try:
        with open(ENCODINGS_FILE, "rb") as f:
            data = pickle.load(f)

        if not isinstance(data, dict):
            raise ValueError("Encoding file must contain a dictionary.")

        encodings = data.get("encodings", [])
        names = data.get("names", [])

        if not isinstance(encodings, list) or not isinstance(names, list):
            raise ValueError("Invalid encoding data format.")

        if len(encodings) != len(names):
            raise ValueError("Encodings and names count do not match.")

        return encodings, names

    except (pickle.PickleError, EOFError, ValueError, OSError) as e:
        print(f"[ERROR] Could not load {ENCODINGS_FILE}: {e}")
        return [], []




def register_live():
    cap = cv2.VideoCapture(0, cv2.CAP_V4L2)

    if not cap.isOpened():
        print("[ERROR] Cannot open camera.")
        return

    known_encodings, known_names = load_encodings()
    
    print("\nLive Registration Mode")
    print("  • Position the person's face in the camera window.")
    print("  • Press 's' to capture.")
    print("  • Press 'q' to quit.\n")

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    try:
        while True:
            ret, frame = cap.read()

            if not ret:
                continue

            cv2.putText(
                frame,
                "Press 's' to capture | 'q' to quit",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )

            cv2.imshow("Live Registration", frame)

            key = cv2.waitKey(1) & 0xFF

            if key == ord("s"):
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                encodings = face_recognition.face_encodings(rgb)

                if not encodings:
                    print("[WARN] No face detected. Try again.")
                    continue

                if len(encodings) > 1:
                    print("[WARN] Multiple faces detected.")
                    print("       Make sure only one person is in the frame.")
                    continue

                name = " ".join(input("Enter name for this face: ").strip().split())

                if not name:
                    print("[WARN] Name cannot be empty.")
                    continue

                if any(existing.lower() == name.lower() for existing in known_names):
                    print(f"[WARN] '{name}' is already registered.")
                    continue

                if not name:
                    print("[WARN] Name cannot be empty.")
                    continue

                if name in known_names:
                    print(f"[WARN] '{name}' is already registered.")
                    continue

                known_encodings.append(encodings[0])
                known_names.append(name)

                save_encodings(known_encodings, known_names)

                print(f"[OK] Registered: {name}")

            elif key == ord("q"):
                break

    finally:
        cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    print("=== Face Registration ===")
    print("1) Register from photos  (faces/<Name>/*.jpg)")
    print("2) Register live from camera")

    choice = input("Choose [1/2]: ").strip()

    if choice == "1":
        register_from_photos()

    elif choice == "2":
        register_live()

    else:
        print("Invalid choice.")
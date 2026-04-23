# 🚗 Driver Drowsiness Detection System

A real-time computer vision system that detects driver drowsiness using facial landmarks and alerts the user to prevent accidents.

---

## 📌 Overview

This project uses **OpenCV** and **MediaPipe Face Mesh** to track eye movements through a webcam. It calculates the **Eye Aspect Ratio (EAR)** to determine whether the driver's eyes are closed for a prolonged period.

If drowsiness is detected, the system:

* Displays warning messages
* Calculates drowsiness percentage
* Triggers an alarm sound

---

## 🧠 How It Works

1. Captures live video using webcam
2. Detects face landmarks using MediaPipe
3. Extracts eye landmark points
4. Computes Eye Aspect Ratio (EAR)
5. Tracks eye closure over frames
6. Triggers alerts based on drowsiness level

---

## ⚙️ Tech Stack

* Python
* OpenCV
* MediaPipe
* Math & Time modules

---

## 📂 Project Structure

```
Driver_Drowsiness_Detection/
│── driver.py        # Main detection script
│── app.py           # Streamlit interface (optional)
│── requirements.txt # Dependencies
│── README.md        # Documentation
```

---

## 🚀 Features

* Real-time eye tracking
* Drowsiness percentage calculation
* Multi-level alerts:

  * SAFE
  * WARNING
  * DANGER
* Cross-platform alarm system
* Lightweight and fast

---

## 🧪 EAR Formula

```
EAR = (||p2 - p6|| + ||p3 - p5||) / (2 * ||p1 - p4||)
```

---

## 📦 Installation

### 1. Clone the repository

```
git clone https://github.com/your-username/driver-drowsiness-detection.git
cd driver-drowsiness-detection
```

### 2. Create virtual environment (Recommended)

```
python3.11 -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

```
pip install opencv-python mediapipe streamlit
```

---

## ▶️ How to Run

### Run OpenCV version:

```
python driver.py
```

### Run Streamlit version (if available):

```
streamlit run app.py
```

---

## ⚠️ Important Notes

* Use Python 3.10 or 3.11
* MediaPipe may not work on newer Python versions (like 3.14)
* Ensure webcam permissions are enabled

---

## 🖥️ Output

* Live webcam feed
* Eye landmark visualization
* Drowsiness percentage
* Status indicators:

  * SAFE
  * WARNING
  * DANGER

---

## 💡 Future Improvements

* Yawning detection
* Head pose tracking
* Night-time detection
* Mobile deployment

---

## ⭐ Support

If you like this project, give it a star ⭐

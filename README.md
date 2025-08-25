# Human Activity Recognition (HAR) with PAMAP2 Dataset

This project uses the **PAMAP2 Physical Activity Monitoring dataset** to build and analyze models for **human activity recognition (HAR)**. The dataset was collected using wearable sensors and includes both household and sport activities performed by multiple subjects.

---

## 📌 Dataset Overview

- **Source**: PAMAP2 Physical Activity Monitoring dataset  
- **Subjects**: 9 individuals (8 male, 1 female), aged ~27 years  
- **Sensors Used**:
  - 3 Inertial Measurement Units (IMUs) (wrist, chest, ankle)
  - 1 Heart Rate monitor  
- **Sampling Rate**:
  - IMUs: 100 Hz
  - HR monitor: ~9 Hz  

Each data file contains **54 columns**:
- Timestamp  
- Activity ID  
- Heart rate (bpm)  
- IMU readings (temperature, 3D-acceleration, gyroscope, magnetometer, orientation)

---

## 🏃 Activities

A total of **18 labeled activities** were performed:

1. Lying  
2. Sitting  
3. Standing  
4. Walking  
5. Running  
6. Cycling  
7. Nordic Walking  
9. Watching TV  
10. Computer Work  
11. Driving Car  
12. Ascending Stairs  
13. Descending Stairs  
16. Vacuum Cleaning  
17. Ironing  
18. Folding Laundry  
19. House Cleaning  
20. Playing Soccer  
24. Rope Jumping  

🔹 `ActivityID = 0` → "other/transient" activities (e.g., transitions, waiting). Should be discarded in analysis.

---

## 📊 Data Summary

- **Total Collected**: ~10 hours of recordings  
- **Labeled Data**: ~8 hours mapped to 18 activity classes  
- **Performed Activities Summary**: Available in `PerformedActivitiesSummary.pdf`, showing duration per subject.  
- **Subject Information**: Available in `subjectInformation.pdf` (age, sex, BMI, HR, handedness).  

---


## ⚙️ Installation & Setup

Clone the repository and install dependencies:

```bash
git clone <your-repo-link>
cd <repo-folder>
pip install -r requirements.txt

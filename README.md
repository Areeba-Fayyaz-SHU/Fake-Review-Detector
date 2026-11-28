# Fake-Review-Detector

**Course:** CSC-302 Software Engineering (BSCS 6th Semester)  
**Institution:** Fatima Business School — Salim Habib University, Karachi  
**Instructor:** Muhammad Umer Mehmood  

### Group Members
* **Areeba Fayyaz** (`S24CSC042`) — Group Lead
* **Hafiz Muhammad Mustafa** (`S24CSC039`)
* **Hassan Mehmood** (`F26CSC111`)

---

## Project Overview
An end-to-end Natural Language Processing (NLP) and Machine Learning web application that detects deceptive, fabricated, and computer-generated e-commerce reviews in real time. Built following Agile Scrum/Kanban principles, the platform achieves **88.97% test accuracy** and features single-review authenticity checking, linguistic trigger highlighting, bulk CSV scanning, and persistent SQLite audit logging.

---

## Repository Structure
* `app.py` — Flask backend REST API and SQLite database manager
* `model/train_model.py` — NLP preprocessing & Logistic Regression training script
* `model/vectorizer.pkl` & `model/classifier.pkl` — Pre-trained TF-IDF & classifier artifacts
* `templates/index.html` — Responsive Tailwind CSS single-page dashboard
* `docs/` — Complete SRS Document (`.docx`), Presentation Deck (`.pptx`), and Tools & Technologies Documentation
* `screenshots/` — System, Trello board, and development tool screenshots
* `Paid_Tools_Links.txt` — External platform links declaration
* `requirements.txt` — Python package dependencies

---

## Installation & Execution Instructions

### 1. Clone the Repository
```bash
git clone [https://github.com/Areeba-Fayyaz-SHU/Fake-Review-Detector.git](https://github.com/Areeba-Fayyaz-SHU/Fake-Review-Detector.git)
cd Fake-Review-Detector

# Traffic Predictive System – Shashi Chowk

This project predicts and visualizes vehicle traffic at Shashi Chowk using a deep learning model trained on real ANPR data. It features an interactive Streamlit dashboard for real-time and historical analysis.

## Setup Instructions

### 1. Clone the Repository
```
git clone <your-repo-url>
cd Traffic_Predictive_System
```

### 2. Create a Python Virtual Environment
```
python -m venv venv
```

### 3. Activate the Virtual Environment
- **Windows:**
  ```
  venv\Scripts\activate
  ```
- **Linux/Mac:**
  ```
  source venv/bin/activate
  ```

### 4. Install Required Packages
```
pip install -r requirements.txt
```

### 5. Set Up the Database
- Ensure MySQL is running and the database/table is created.
- Import the CSV data into MySQL as described in the project documentation.

### 6. Run the Streamlit Dashboard
- For the main dashboard:
  ```
  streamlit run dashboard.py
  ```
- For the Shashi Chowk dashboard:
  ```
  streamlit run dashboard_shashi_chowk.py
  ```

---

## Notes
- Update MySQL credentials in `dashboard_shashi_chowk.py` if needed.
- The dashboard will connect to the MySQL database to fetch real traffic data.
- For any issues, check the requirements and ensure all dependencies are installed.

---

**Enjoy exploring and predicting traffic at Shashi Chowk!** 
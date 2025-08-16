import mysql.connector

# Connect to MySQL
conn = mysql.connector.connect(
    host='localhost',
    user='root',         # Change if needed
    password='',         # Change if needed
    database='efkon_traffic_prediction'
)
cursor = conn.cursor()

# Adjust columns as per your CSV structure
create_table_query = """
CREATE TABLE IF NOT EXISTS shashi_chowk_test_data (
    id INT AUTO_INCREMENT PRIMARY KEY,
    minute DATETIME,
    ARM_CODE VARCHAR(50),
    vehicle_count INT,
    hour INT,
    day_of_week INT,
    is_weekend TINYINT(1),
    is_peak_hour TINYINT(1),
    avg_speed FLOAT
    -- Add more columns here if your CSV has more
);
"""

cursor.execute(create_table_query)
conn.commit()
cursor.close()
conn.close()

print("Table created successfully.")
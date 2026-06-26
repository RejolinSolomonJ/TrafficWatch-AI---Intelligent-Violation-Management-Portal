import sqlite3
import os
import json
from datetime import datetime
from app.config import GLOBAL_CONFIG

DB_PATH = GLOBAL_CONFIG["database"]["db_path"]

def get_db_connection(db_path=None):
    if db_path is None:
        db_path = DB_PATH
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    return conn

def init_db(db_path=None):
    if db_path is None:
        db_path = DB_PATH
    conn = get_db_connection(db_path)
    cursor = conn.cursor()

    # Create Violations Table
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS violations (
        id TEXT PRIMARY KEY,
        timestamp TEXT NOT NULL,
        violation_type TEXT NOT NULL,
        vehicle_type TEXT NOT NULL,
        track_id INTEGER NOT NULL,
        license_plate TEXT NOT NULL,
        confidence REAL NOT NULL,
        frame_path TEXT,
        is_notified INTEGER DEFAULT 0,
        status TEXT DEFAULT 'Logged'
    )
    """)

    # Create Vehicle Registry Table
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS vehicle_registry (
        license_plate TEXT PRIMARY KEY,
        owner_name TEXT NOT NULL,
        owner_phone TEXT NOT NULL,
        owner_email TEXT NOT NULL,
        vehicle_model TEXT NOT NULL,
        vehicle_color TEXT NOT NULL
    )
    """)

    # Insert mock vehicles to registry if table is empty
    cursor.execute("SELECT COUNT(*) FROM vehicle_registry")
    if cursor.fetchone()[0] == 0:
        mock_registry = [
            ("MH12DE1432", "Rajesh Kumar", "+91 98765 43210", "rajesh@example.com", "Blue Sedan (Honda City)", "Blue"),
            ("DL3CAY9999", "Amit Sharma", "+91 87654 32109", "amit@example.com", "Red SUV (Hyundai Creta)", "Red"),
            ("KA51MB4567", "Priya Patel", "+91 76543 21098", "priya@example.com", "Grey Hatchback (Maruti Swift)", "Grey"),
            ("HR26CL8888", "Vikram Singh", "+91 65432 10987", "vikram@example.com", "Gold Sedan (Hyundai Verna)", "Gold"),
            ("UP16TR7777", "Suresh Gupta", "+91 95432 87654", "suresh@example.com", "Hero Splendor Motorcycle", "Green"),
            ("GJ01HE1212", "Rahul Mehta", "+91 94321 09876", "rahul@example.com", "Suzuki Access Scooter", "Purple")
        ]
        cursor.executemany("""
        INSERT INTO vehicle_registry (license_plate, owner_name, owner_phone, owner_email, vehicle_model, vehicle_color)
        VALUES (?, ?, ?, ?, ?, ?)
        """, mock_registry)
        conn.commit()
        print("Database pre-seeded with mock vehicle registry.")

    conn.close()

def add_violation(violation_id, violation_type, vehicle_type, track_id, license_plate, confidence, frame_path, db_path=None):
    conn = get_db_connection(db_path)
    cursor = conn.cursor()
    timestamp = datetime.now().isoformat()
    try:
        cursor.execute("""
        INSERT INTO violations (id, timestamp, violation_type, vehicle_type, track_id, license_plate, confidence, frame_path, is_notified, status)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0, 'Logged')
        """, (violation_id, timestamp, violation_type, vehicle_type, track_id, license_plate, confidence, frame_path))
        conn.commit()
    except sqlite3.IntegrityError:
        # Violation already logged (e.g. same track id and violation type)
        pass
    finally:
        conn.close()

def update_violation_status(violation_id, is_notified, status, db_path=None):
    conn = get_db_connection(db_path)
    cursor = conn.cursor()
    cursor.execute("""
    UPDATE violations
    SET is_notified = ?, status = ?
    WHERE id = ?
    """, (1 if is_notified else 0, status, violation_id))
    conn.commit()
    conn.close()

def get_violations(limit=50, offset=0, violation_type=None, license_plate=None, db_path=None):
    conn = get_db_connection(db_path)
    cursor = conn.cursor()
    
    query = "SELECT * FROM violations"
    params = []
    conditions = []
    
    if violation_type:
        conditions.append("violation_type = ?")
        params.append(violation_type)
    if license_plate:
        conditions.append("license_plate LIKE ?")
        params.append(f"%{license_plate}%")
        
    if conditions:
        query += " WHERE " + " AND ".join(conditions)
        
    query += " ORDER BY timestamp DESC LIMIT ? OFFSET ?"
    params.extend([limit, offset])
    
    cursor.execute(query, params)
    rows = cursor.fetchall()
    conn.close()
    return [dict(row) for row in rows]

def get_violation_by_id(violation_id, db_path=None):
    conn = get_db_connection(db_path)
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM violations WHERE id = ?", (violation_id,))
    row = cursor.fetchone()
    conn.close()
    return dict(row) if row else None

def lookup_vehicle(license_plate, db_path=None):
    conn = get_db_connection(db_path)
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM vehicle_registry WHERE license_plate = ?", (license_plate,))
    row = cursor.fetchone()
    
    if row:
        result = dict(row)
        conn.close()
        return result
        
    # Generate mock RTO registration dynamically if not found
    import random
    
    # Seed based on license_plate to get consistent results for the same plate
    random.seed(license_plate)
    
    first_names = ["Rajesh", "Amit", "Priya", "Vikram", "Suresh", "Rahul", "Karan", "Sneha", 
                   "Rohan", "Nisha", "Arjun", "Deepika", "Vijay", "Anjali", "Sanjay", "Kiran"]
    last_names = ["Kumar", "Sharma", "Patel", "Singh", "Gupta", "Mehta", "Malhotra", "Rao", 
                  "Das", "Reddy", "Nair", "Sen", "Yadav", "Joshi", "Verma", "Pillai"]
    models = ["Sedan (Honda City)", "SUV (Hyundai Creta)", "Hatchback (Maruti Swift)", 
              "Sedan (Hyundai Verna)", "Motorcycle (Hero Splendor)", "Scooter (Suzuki Access)",
              "Compact SUV (Tata Nexon)", "Premium Hatchback (Tata Altroz)", 
              "SUV (Mahindra XUV700)", "Sedan (Skoda Slavia)"]
    colors = ["Blue", "Red", "Grey", "Gold", "Green", "Purple", "White", "Black", "Silver", "Brown"]
    
    owner_name = f"{random.choice(first_names)} {random.choice(last_names)}"
    owner_phone = f"+91 {random.randint(70000, 99999)} {random.randint(10000, 99999)}"
    owner_email = f"{owner_name.lower().replace(' ', '')}@example.com"
    vehicle_color = random.choice(colors)
    vehicle_model = f"{vehicle_color} {random.choice(models)}"
    
    # Reset seed to random for other parts of the application
    random.seed(None)
    
    try:
        cursor.execute("""
        INSERT INTO vehicle_registry (license_plate, owner_name, owner_phone, owner_email, vehicle_model, vehicle_color)
        VALUES (?, ?, ?, ?, ?, ?)
        """, (license_plate, owner_name, owner_phone, owner_email, vehicle_model, vehicle_color))
        conn.commit()
    except sqlite3.IntegrityError:
        pass
        
    cursor.execute("SELECT * FROM vehicle_registry WHERE license_plate = ?", (license_plate,))
    row = cursor.fetchone()
    result = dict(row) if row else None
    conn.close()
    return result

def get_violation_stats(db_path=None):
    conn = get_db_connection(db_path)
    cursor = conn.cursor()
    
    # Counts by violation type
    cursor.execute("SELECT violation_type, COUNT(*) as count FROM violations GROUP BY violation_type")
    by_type = {row["violation_type"]: row["count"] for row in cursor.fetchall()}
    
    # Total violations
    cursor.execute("SELECT COUNT(*) FROM violations")
    total = cursor.fetchone()[0]
    
    # Notified vs Not Notified
    cursor.execute("SELECT is_notified, COUNT(*) as count FROM violations GROUP BY is_notified")
    notification_stats = {str(row["is_notified"]): row["count"] for row in cursor.fetchall()}
    
    conn.close()
    return {
        "total": total,
        "by_type": by_type,
        "notification_stats": notification_stats
    }

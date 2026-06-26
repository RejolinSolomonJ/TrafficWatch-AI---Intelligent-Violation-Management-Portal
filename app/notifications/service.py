import os
import time
import logging
from abc import ABC, abstractmethod
from app.config import GLOBAL_CONFIG
from app.database import lookup_vehicle, update_violation_status

# Configure logging for notifications
logger = logging.getLogger("NotificationService")
logger.setLevel(logging.INFO)

# Create file handler for notification logging
log_file_path = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), "notification_alerts.log")
fh = logging.FileHandler(log_file_path, mode='a')
formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
fh.setFormatter(formatter)
logger.addHandler(fh)

class BaseNotificationService(ABC):
    @abstractmethod
    def send_owner_alert(self, violation_id, license_plate, violation_type, timestamp, frame_path):
        pass

    @abstractmethod
    def send_control_room_alert(self, violation_id, violation_type, license_plate, confidence):
        pass

class MockNotificationService(BaseNotificationService):
    def __init__(self):
        self.sms_enabled = GLOBAL_CONFIG["notifications"]["sms_enabled"]
        self.whatsapp_enabled = GLOBAL_CONFIG["notifications"]["whatsapp_enabled"]
        self.log_fallback = GLOBAL_CONFIG["notifications"]["log_fallback"]
        print("MockNotificationService initialized.")

    def send_owner_alert(self, violation_id, license_plate, violation_type, timestamp, frame_path):
        # 1. Lookup vehicle owner in registry database
        owner_info = lookup_vehicle(license_plate)
        
        if owner_info:
            owner_name = owner_info["owner_name"]
            phone = owner_info["owner_phone"]
            email = owner_info["owner_email"]
            vehicle = owner_info["vehicle_model"]
        else:
            owner_name = "Unknown Owner"
            phone = "+91 XXXXX XXXXX"
            email = "unknown@rto.gov.in"
            vehicle = "Unknown Vehicle"

        # Format violation name
        violation_display = violation_type.replace("_", " ").title()

        # 2. Build mock message contents
        sms_msg = (
            f"ALERT: Vehicle {license_plate} ({vehicle}) owned by {owner_name} was detected committing a "
            f"'{violation_display}' violation at {timestamp}. Evidence frame saved to {frame_path}. "
            f"Challan ticket ID: {violation_id}. Please drive safely."
        )
        
        whatsapp_msg = (
            f"*Traffic Violation Detected*\n\n"
            f"*Challan ID:* {violation_id}\n"
            f"*Vehicle:* {license_plate} ({vehicle})\n"
            f"*Owner:* {owner_name}\n"
            f"*Violation:* {violation_display}\n"
            f"*Time:* {timestamp}\n\n"
            f"Please review the violation report. An automated ticket has been logged into the traffic database."
        )

        # 3. Simulate sending SMS
        if self.sms_enabled:
            log_msg = f"[MOCK SMS] To: {phone} | Message: {sms_msg}"
            logger.info(log_msg)
            if self.log_fallback:
                print(f"\n[SMS] \033[93m{log_msg}\033[0m")

        # 4. Simulate sending WhatsApp
        if self.whatsapp_enabled:
            log_msg = f"[MOCK WHATSAPP] To: {phone} | Message: {whatsapp_msg}"
            logger.info(log_msg)
            if self.log_fallback:
                print(f"\n[WHATSAPP] \033[96m{log_msg}\033[0m")

        # 5. Update violation DB notification status to "Sent"
        update_violation_status(violation_id, is_notified=True, status="Sent")
        return True

    def send_control_room_alert(self, violation_id, violation_type, license_plate, confidence):
        violation_display = violation_type.replace("_", " ").title()
        alert_msg = (
            f"[CONTROL ROOM ALERT] Violation ID: {violation_id} | Type: {violation_display} | "
            f"Plate: {license_plate} | Confidence: {confidence:.2f}"
        )
        logger.info(alert_msg)
        if self.log_fallback:
            print(f"[ALERT] \033[91m{alert_msg}\033[0m")
        return True

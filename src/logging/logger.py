import os
import sys
import logging
from datetime import datetime

# Creating logs folder
LOGS_DIR = "logs"
os.makedirs(LOGS_DIR, exist_ok = True)

# Timestamp for logs file
LOGS_FILE = f"{datetime.now().strftime('%m_%d_%Y_%H_%M_%S')}.log"
LOGS_FILE_PATH = os.path.join(LOGS_DIR, LOGS_FILE)

# Configuration
logging.basicConfig(
    filename = LOGS_FILE_PATH,
    format = "[%(asctime)s] %(levelname)s %(name)s : %(message)s",
    level = logging.INFO
)

# Test log
if __name__ == "__main__":
    logging.info("Logging started.")
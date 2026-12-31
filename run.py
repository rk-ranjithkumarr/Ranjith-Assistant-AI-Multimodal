import os
from app.main import create_app

if __name__ == "__main__":
    create_app().run(host="127.0.0.1", port=int(os.getenv("APP_PORT", "5000")))

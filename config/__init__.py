from dotenv import load_dotenv
load_dotenv(override=True)

from config.settings import get_settings, Settings

__all__ = ["get_settings", "Settings"]

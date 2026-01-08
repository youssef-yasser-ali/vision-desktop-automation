import logging
import time
import platform
import subprocess
from pathlib import Path
from typing import Optional
import pyautogui

from .vision_grounding import VisionGrounder

# Configure PyAutoGUI safety
pyautogui.PAUSE = 0.3
pyautogui.FAILSAFE = True

logger = logging.getLogger(__name__)


class DesktopAutomation:
    """Handles desktop automation tasks."""
    
    def __init__(self, vision_grounding: VisionGrounder):
        """
        Initialize automation controller.
        
        Args:
            vision_grounding: VisionGrounder instance for icon detection
        """
        self.vision = vision_grounding
        self.screenshot_dir = Path("screenshots")
        self.output_dir = Path.home() / "Desktop" / "Output"
        
        # Create directories
        self.screenshot_dir.mkdir(exist_ok=True)
        self.output_dir.mkdir(exist_ok=True)
        
        logger.info(f"Screenshot directory: {self.screenshot_dir}")
        logger.info(f"Output directory: {self.output_dir}")
    
    def capture_screenshot(self, filename: str = "desktop.png") -> str:
        """
        Capture desktop screenshot.
        
        Args:
            filename: Name for the screenshot file
            
        Returns:
            Path to the saved screenshot
        """
        filepath = self.screenshot_dir / filename
        screenshot = pyautogui.screenshot()
        screenshot.save(filepath)
        logger.info(f"📸 Screenshot saved: {filepath}")
        return str(filepath)
    
    def find_and_click_icon(
        self, 
        icon_name: str = "notepad",
        max_retries: int = 3
    ) -> bool:
        """
        Find and launch an application.
        
        Args:
            icon_name: Name of the application (e.g., "TextEdit", "Notepad")
            max_retries: Maximum number of retry attempts
            
        Returns:
            True if successful, False otherwise
        """
        system = platform.system()
        
        # On macOS, use 'open' command directly - much more reliable
        if system == "Darwin":
            logger.info(f"🚀 Launching {icon_name} on macOS...")
            return self._launch_macos(icon_name)
        
        # On Windows, use vision-based detection
        for attempt in range(max_retries):
            logger.info(f"🔍 Attempt {attempt + 1}/{max_retries} to find '{icon_name}'")
            
            screenshot_path = self.capture_screenshot(f"attempt_{attempt + 1}.png")
            
            coords = self.vision.ground_icon(
                screenshot_path,
                target_description=f"{icon_name} icon"
            )
            
            if coords:
                x, y = coords
                logger.info(f"🎯 Clicking icon at ({x}, {y})")
                
                # Click the icon
                pyautogui.moveTo(x, y, duration=0.3)
                time.sleep(0.2)
                pyautogui.doubleClick()
                
                # Wait for application to launch
                time.sleep(2)
                
                logger.info(f"✓ {icon_name} launched successfully!")
                return True
            
            if attempt < max_retries - 1:
                logger.warning(f"⏳ Icon not found, retrying...")
                time.sleep(1)
        
        logger.error(f"✗ Failed to find and launch '{icon_name}'")
        return False
    
    def _launch_macos(self, app_name: str) -> bool:
        """
        Launch application on macOS using 'open' command.
        This is the most reliable method on macOS.
        
        Args:
            app_name: Name of the application
            
        Returns:
            True if successful, False otherwise
        """
        try:
            # Map common names to actual macOS app names
            app_map = {
                'notepad': 'TextEdit',
                'textedit': 'TextEdit',
                'text edit': 'TextEdit',
                'notes': 'Notes',
                'safari': 'Safari',
                'chrome': 'Google Chrome',
                'firefox': 'Firefox'
            }
            
            actual_app = app_map.get(app_name.lower(), app_name)
            
            logger.info(f"   Launching {actual_app}...")
            
            # Launch the app
            result = subprocess.run(
                ['open', '-a', actual_app],
                capture_output=True,
                text=True,
                timeout=5
            )
            
            if result.returncode != 0:
                logger.error(f"   Failed to launch: {result.stderr}")
                return False
            
            # Wait for app to launch
            time.sleep(2)
            
            # For text editors, create a new document
            if actual_app in ['TextEdit', 'Notes']:
                logger.info(f"   Creating new document...")
                pyautogui.hotkey('command', 'n')
                time.sleep(1)
            
            # Bring app to front
            subprocess.run(['osascript', '-e', f'tell application "{actual_app}" to activate'])
            time.sleep(0.5)
            
            logger.info(f"✓ {actual_app} launched successfully!")
            return True
            
        except Exception as e:
            logger.error(f"✗ Failed to launch {app_name}: {e}")
            return False
    
    def type_text(self, text: str, interval: float = 0.01):
        """
        Type text with specified interval between characters.
        
        Args:
            text: Text to type
            interval: Delay between characters
        """
        # Small delay to ensure window is ready
        time.sleep(0.5)
        
        # On macOS, click in window first to ensure focus
        if platform.system() == "Darwin":
            screen_width, screen_height = pyautogui.size()
            center_x = screen_width // 2
            center_y = screen_height // 2
            
            # Click in center to focus window
            pyautogui.click(center_x, center_y)
            time.sleep(0.3)
        
        logger.info(f"⌨️  Typing {len(text)} characters...")
        
        # Type the text
        try:
            pyautogui.write(text, interval=interval)
            logger.info(f"✓ Text typed successfully")
        except Exception as e:
            logger.error(f"✗ Error typing text: {e}")
            # Fallback: use typewrite which is more reliable on macOS
            for char in text:
                pyautogui.press(char if char.isalnum() else 'space')
                time.sleep(interval)
    
    def save_file(self, filename: str):
        """
        Save file using keyboard shortcuts.
        
        Args:
            filename: Name of the file to save
        """
        filepath = str(self.output_dir / filename)
        logger.info(f"💾 Saving as: {filepath}")
        
        # Ensure output directory exists
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        if platform.system() == "Darwin":
            # macOS save workflow
            self._save_file_macos(filename)
        else:
            # Windows save workflow
            self._save_file_windows(filepath)
        
        logger.info(f"✓ File saved: {filename}")
    
    def _save_file_macos(self, filename: str):
        """
        Save file on macOS using keyboard shortcuts.
        
        Args:
            filename: Name of the file
        """
        # Open save dialog
        pyautogui.hotkey('command', 's')
        time.sleep(1.5)
        
        # Use Command+Shift+G to open "Go to folder" dialog
        pyautogui.hotkey('command', 'shift', 'g')
        time.sleep(0.8)
        
        # Type the output directory path
        directory_path = str(self.output_dir)
        logger.info(f"   Navigating to: {directory_path}")
        
        # Clear any existing path and type new one
        pyautogui.hotkey('command', 'a')
        time.sleep(0.2)
        pyautogui.write(directory_path, interval=0.01)
        time.sleep(0.5)
        
        # Press Enter to navigate to folder
        pyautogui.press('enter')
        time.sleep(1)
        
        # Now type the filename
        logger.info(f"   Typing filename: {filename}")
        pyautogui.hotkey('command', 'a')  # Select existing filename
        time.sleep(0.2)
        pyautogui.write(filename, interval=0.01)
        time.sleep(0.5)
        
        # Press Enter to save
        pyautogui.press('enter')
        time.sleep(1)
        
        # Handle "file already exists" dialog if it appears
        # Press Enter again to confirm overwrite
        pyautogui.press('enter')
        time.sleep(0.5)
    
    def _save_file_windows(self, filepath: str):
        """
        Save file on Windows using keyboard shortcuts.
        
        Args:
            filepath: Full path including filename
        """
        # Open save dialog
        pyautogui.hotkey('ctrl', 's')
        time.sleep(0.8)
        
        # Type full filepath
        pyautogui.write(filepath, interval=0.01)
        time.sleep(0.3)
        
        # Press Enter to save
        pyautogui.press('enter')
        time.sleep(0.5)
    
    def close_window(self):
        """Close active window using keyboard shortcut."""
        if platform.system() == "Windows":
            pyautogui.hotkey('alt', 'f4')
        else:
            # macOS: Use Command+W to close window
            pyautogui.hotkey('command', 'w')
        
        time.sleep(0.8)
        logger.info("🗙 Window closed")
    
    def move_mouse_away(self):
        """Move mouse to corner to avoid interfering with detection."""
        screen_width, screen_height = pyautogui.size()
        pyautogui.moveTo(screen_width - 10, screen_height - 10, duration=0.2)
import logging
import time
import platform
from pathlib import Path

from .vision_grounding import VisionGrounder
from .automation import DesktopAutomation
from .utils import BlogPostClient, setup_logging

logger = logging.getLogger(__name__)


def get_platform_icon_name():
    """Get the appropriate test icon name for the current platform."""
    system = platform.system()
    
    if system == "Darwin": 
        return "TextEdit"  
    elif system == "Windows":
        return "notepad" 
    else:
        return "firefox"  


def get_object_name_from_user(default: str = None) -> str:
    """Get object name from user input."""
    system = platform.system()
    
    if default is None:
        default = get_platform_icon_name()
    
    # Show helpful tips
    logger.info("\n💡 Tips for finding objects:")
    if system == "Darwin": 
        logger.info("   - Apps in Dock: 'TextEdit', 'safari', 'chrome', 'messages', 'mail', 'finder'")
        logger.info("   - Desktop icons: drag an app to desktop first")
        logger.info("   - Note: Searches directly on desktop/dock (does NOT open Finder)")
    elif system == "Windows":
        logger.info("   - Desktop icons: 'notepad', 'chrome', 'firefox', 'excel', 'word'")
        logger.info("   - Taskbar icons: name of the application")
    else:
        logger.info("   - Try common application names")
    
    # Prompt user
    logger.info(f"\n📝 Enter the name of the object/icon you want to find:")
    logger.info(f"   (Press Enter to use default: '{default}')")
    print(f"\nObject name (default: {default}): ", end="", flush=True)
    
    try:
        user_input = input().strip()
        if user_input:
            return user_input
        else:
            return default
    except (EOFError, KeyboardInterrupt):
        logger.info(f"\n⚠️  Using default: {default}")
        return default


def run_automation(object_name: str = None):
    """Main automation workflow."""


    setup_logging()
    
    logger.info("=" * 70)
    logger.info("  VISION-BASED DESKTOP AUTOMATION")
    logger.info("=" * 70)
    logger.info(f"Platform: {platform.system()} {platform.release()}")
    
    # Check platform
    if platform.system() != "Windows":
        logger.warning("⚠️  This automation is designed for Windows")
        logger.warning("⚠️  Running on macOS/Linux - using platform-specific adjustments")
    
    # Initialize systems
    logger.info("\n🚀 Initializing systems...")
    vision = VisionGrounder()
    automation = DesktopAutomation(vision)
    
    # Get object name - use provided, prompt user, or use default
    if object_name is None:
        object_name = get_object_name_from_user()
    
    logger.info(f"\n🎯 Target object: '{object_name}'")
    
    # Fetch blog posts
    posts = BlogPostClient.fetch_posts(limit=10)
    
    if not posts:
        logger.error("✗ No posts fetched, aborting automation")
        return
    
    # Process each post
    successful = 0
    failed = 0
    
    for i, post in enumerate(posts, 1):
        logger.info(f"\n{'='*70}")
        logger.info(f"  Processing Post {i}/{len(posts)} (ID: {post['id']})")
        logger.info(f"{'='*70}")
        
        try:
            # 1. Find and launch application
            if not automation.find_and_click_icon(object_name):
                logger.error(f"✗ Failed to launch {object_name} for post {post['id']}")
                failed += 1
                continue
            
            # 2. Type post content
            content = BlogPostClient.format_post(post)
            automation.type_text(content)
            time.sleep(0.5)
            
            # 3. Save file
            filename = f"post_{post['id']}.txt"
            automation.save_file(filename)
            
            # 4. Close application
            automation.close_window()
            
            successful += 1
            logger.info(f"✓ Post {post['id']} completed successfully")
            
            # Small delay between posts
            time.sleep(1)
            
        except Exception as e:
            logger.error(f"✗ Error processing post {post['id']}: {e}")
            failed += 1
            
            # Try to close any open windows
            try:
                automation.close_window()
            except:
                pass
    
    # Show summary of the automation
    logger.info(f"\n{'='*70}")
    logger.info("  AUTOMATION COMPLETE")
    logger.info(f"{'='*70}")
    logger.info(f"✓ Successful: {successful}/{len(posts)}")
    logger.info(f"✗ Failed: {failed}/{len(posts)}")
    logger.info(f"📁 Output directory: {automation.output_dir}")


def test_vision_grounding():
    """Test vision grounding on current desktop to ensure the model is working correctly."""
    setup_logging()
    
    logger.info("=" * 70)
    logger.info("  VISION GROUNDING TEST")
    logger.info("=" * 70)
    logger.info(f"Platform: {platform.system()} {platform.release()}")
    
    # Initialize vision
    vision = VisionGrounder()
    
    # Capture screenshot
    screenshot_dir = Path("screenshots")
    screenshot_dir.mkdir(exist_ok=True)
    screenshot_path = screenshot_dir / "test_desktop.png"
    
    import pyautogui
    screenshot = pyautogui.screenshot()
    screenshot.save(screenshot_path)
    logger.info(f"\n📸 Screenshot saved: {screenshot_path}")
    logger.info(f"   Resolution: {screenshot.size}")
    
    # Get user input for what to search
    system = platform.system()
    
    if system == "Darwin":  # macOS
        logger.info("\n💡 Tip: On macOS, try searching for apps directly in the Dock:")
        logger.info("   - TextEdit, safari, chrome, messages, mail, calendar, finder, etc.")
        logger.info("   - Note: Searches directly on desktop/dock (does NOT open Finder)")
        default_target = "TextEdit"
    elif system == "Windows":
        logger.info("\n💡 Tip: On Windows, search for desktop icons:")
        logger.info("   - notepad, chrome, firefox, excel, word, etc.")
        default_target = "notepad"
    else:
        logger.info("\n💡 Tip: Try common application names")
        default_target = "firefox"
    
    # Allow user to specify target
    print(f"\nWhat icon/app do you want to find? (default: {default_target})")
    print("Press Enter to use default, or type app name: ", end="", flush=True)
    
    try:
        import sys
        import select
        
        # 5 second timeout
        if system != "Windows":

            ready, _, _ = select.select([sys.stdin], [], [], 5.0)
            if ready:
                user_input = sys.stdin.readline().strip()
            else:
                user_input = ""
        else:

            user_input = input()
    except:
        user_input = ""
    
    target = user_input if user_input else default_target
    
    # Test grounding
    logger.info(f"\n🔍 Searching for '{target}' icon...")
    coords = vision.ground_icon(str(screenshot_path), f"{target} icon")
    
    if coords:
        logger.info(f"\n✓ Successfully located icon at {coords}")
        
        # Annotate screenshot
        annotated_path = screenshot_dir / "annotated_test.png"
        vision.annotate_screenshot(
            str(screenshot_path),
            coords,
            str(annotated_path),
            f"{target.title()} Icon"
        )
        
        # Print summary
        logger.info(f"\n{'='*70}")
        logger.info("  TEST RESULTS")
        logger.info(f"{'='*70}")
        logger.info(f"✓ Icon detected at coordinates: {coords}")
        logger.info(f"✓ Original screenshot: {screenshot_path}")
        logger.info(f"✓ Annotated screenshot: {annotated_path}")
        logger.info(f"\n💡 You can open the annotated screenshot to see the detection:")
        
        if system == "Darwin":
            logger.info(f"   open {annotated_path}")
        elif system == "Windows":
            logger.info(f"   explorer {annotated_path}")
        else:
            logger.info(f"   xdg-open {annotated_path}")
        
    else:
        logger.warning("\n✗ Could not locate icon")
        logger.info("\n🔧 Troubleshooting tips:")
        
        if system == "Darwin":
            logger.info("1. Make sure the app is visible in the Dock at the bottom")
            logger.info("2. Try different app names: 'TextEdit', 'safari', 'chrome', 'finder'")
            logger.info("3. For desktop icons, drag an app to the desktop first")
            logger.info("4. Note: This searches directly on desktop/dock (does NOT open Finder)")
        elif system == "Windows":
            logger.info("1. Make sure the icon is visible on the desktop")
            logger.info("2. Try different descriptions: 'notepad', 'chrome', 'firefox'")
            logger.info("3. Check that icon is not obscured by windows")
        else:
            logger.info("1. Make sure the application icon is visible")
            logger.info("2. Try different app names")
        
        logger.info(f"\n📸 Check the screenshot at: {screenshot_path}")


def main():
    """Entry point for the automation."""
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == "--test":
        test_vision_grounding()

    elif len(sys.argv) > 1 and sys.argv[1] == "--object" and len(sys.argv) > 2:
        object_name = sys.argv[2]
        run_automation(object_name=object_name)

    else:
        run_automation()


if __name__ == "__main__":
    main()
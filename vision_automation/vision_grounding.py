import logging
import platform
from typing import Optional, Tuple, List
from PIL import Image, ImageDraw, ImageFont
import numpy as np

from .config import VISION_MODEL_NAME

logger = logging.getLogger(__name__)


class VisionGrounder:
    
    def __init__(self, model_name: str = None):
        
        if model_name is None:
            model_name = VISION_MODEL_NAME
        logger.info("Initializing Vision Grounding System...")
        
        try:
            from ultralytics import YOLO
            
            logger.info(f"Loading model: {model_name}")
            logger.info("⏳ This may take a few minutes on first run...")
            
            self.model = YOLO(model_name)
            
            logger.info("✓ Vision model loaded successfully!")
            
        except Exception as e:
            logger.error(f"Failed to load vision model: {e}")
            self.model = None
    
    def ground_icon(
        self,
        screenshot_path: str,
        target_description: str = "notepad icon"
    ) -> Optional[Tuple[int, int]]:
        """
        Locate icon directly on desktop/dock using vision-language model.
        Searches directly on the desktop screenshot - does NOT open Finder or use Spotlight.
        Can find ANY icon/button by description without pre-training.
        """
        if self.model is None:
            logger.error("Vision model not available!")
            return None
        
        try:
            # Load and prepare image
            image = Image.open(screenshot_path)
            original_size = image.size
            
            if image.mode != "RGB":
                image = image.convert("RGB")
            
            # Clean target description
            clean_target = target_description.lower().strip()
            
            # Strategy: Try multiple approaches
            # 1. Region-based search (more focused)
            # 2. Full image search (fallback)
            
            # coords = self._search_with_regions(image, clean_target, original_size)
            
            # if coords:
            #     return coords
            
            # Fallback: search entire image
            logger.info("Trying full-image search...")
            coords = self._search_full_image(image, clean_target, original_size)
            
            return coords
            
        except Exception as e:
            import traceback
            logger.error(f"Error during grounding: {e}")
            logger.debug(traceback.format_exc())
            return None
    
    def _search_with_regions(
        self,
        image: Image.Image,
        target: str,
        original_size: Tuple[int, int]
    ) -> Optional[Tuple[int, int]]:
        """
        Search directly in platform-specific regions (dock/desktop) for better accuracy.
        Does NOT open Finder or use Spotlight - searches directly on the screenshot.
        """
        width, height = image.size
        system = platform.system()
        
        # Define search regions based on platform
        if system == "Windows":
            # Desktop icons typically on left and top
            regions = [
                ("left_desktop", (0, 0, int(width * 0.4), height)),
                ("top_area", (0, 0, width, int(height * 0.5))),
                ("full_desktop", (0, 0, width, height))
            ]
        elif system == "Darwin":
            # macOS: dock at bottom
            dock_height = int(height * 0.1)
            regions = [
                ("dock", (0, height - dock_height, width, height)),
                ("desktop", (0, 0, width, int(height * 0.9)))
            ]
        else:
            regions = [("full", (0, 0, width, height))]
        
        # Try each region
        for region_name, bbox in regions:
            logger.info(f"🔍 Searching in: {region_name}")
            
            # Crop to region
            region_img = image.crop(bbox)
            region_offset = (bbox[0], bbox[1])
            
            # Search in this region
            result = self._detect_in_image(
                region_img,
                target,
                region_offset,
                original_size
            )
            
            if result:
                return result
        
        return None
    
    def _search_full_image(
        self,
        image: Image.Image,
        target: str,
        original_size: Tuple[int, int]
    ) -> Optional[Tuple[int, int]]:
        """Search entire image."""
        return self._detect_in_image(image, target, (0, 0), original_size)
    
    def _detect_in_image(
        self,
        image: Image.Image,
        target: str,
        offset: Tuple[int, int],
        original_size: Tuple[int, int]
    ) -> Optional[Tuple[int, int]]:
        """
        Run detection on an image region.
        """
        # Try different prompt strategies
        prompts = [
            f"{target}",  # Simple
            f"{target} icon",  # With icon
            f"desktop {target} icon",  # With context
            f"application icon {target}",  # Different phrasing
        ]
        
        for prompt in prompts:
            logger.debug(f"  Trying prompt: '{prompt}'")
            
            coords = self._run_detection(image, prompt, offset, original_size)
            
            if coords:
                return coords
        
        return None
    
    def _run_detection(
        self,
        image: Image.Image,
        prompt: str,
        offset: Tuple[int, int],
        original_size: Tuple[int, int]
    ) -> Optional[Tuple[int, int]]:
        """
        Run model inference and parse results using YOLOE-26.
        YOLOE-26 supports open-vocabulary detection via text prompts.
        """
        try:
            # YOLOE-26 open-vocabulary detection using text prompts
            # Try to set text prompts for open-vocabulary detection
            try:
                # Check if model supports text prompts
                if hasattr(self.model, 'set_classes') and hasattr(self.model, 'get_text_pe'):
                    logger.debug(f"    Setting text prompt: '{prompt}'")
                    # Get text prompt embeddings
                    text_pe = self.model.get_text_pe([prompt])
                    if text_pe is not None:
                        # Set classes with text prompt embeddings
                        self.model.set_classes([prompt], text_pe)
                        logger.debug(f"    Text prompt set successfully")
            except Exception as e:
                logger.debug(f"    Could not set text prompt (may use prompt-free mode): {e}")
            
            # Run inference with lower confidence for icon detection
            # YOLOE-26 supports open-vocabulary, so it should detect objects based on text prompts
            results = self.model.predict(
                source=image,
                conf=0.1,  # Lower confidence threshold for icons (they can be small)
                verbose=False,
                imgsz=1280  # Use larger image size for better detection of small icons
            )
            
            if not results or len(results) == 0:
                logger.debug(f"    No results returned from model")
                return None
            
            result = results[0]
            
            # Extract boxes from results
            boxes = result.boxes
            
            if boxes is None or len(boxes) == 0:
                logger.debug(f"    No boxes detected in image")
                return None
            
            logger.debug(f"    Found {len(boxes)} total detections")
            
            # Get all bounding boxes with their confidence scores
            bboxes = []
            for i, box in enumerate(boxes):
                # Get box coordinates (xyxy format)
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                # Get confidence score
                conf = float(box.conf[0].cpu().numpy()) if hasattr(box, 'conf') and box.conf is not None else 0.0
                
                logger.debug(f"    Detection {i}: bbox=({int(x1)},{int(y1)},{int(x2)},{int(y2)}), conf={conf:.3f}")
                
                bboxes.append([int(x1), int(y1), int(x2), int(y2), conf])
            
            if not bboxes:
                logger.debug(f"    No bounding boxes extracted")
                return None
            
            # Filter valid detections (icons should be small and roughly square)
            valid = self._filter_bboxes([b[:4] for b in bboxes], image.size)
            
            if not valid:
                logger.debug(f"    No valid icon detections after filtering")
                # If no valid icons, try using all detections sorted by confidence
                logger.debug(f"    Trying all detections sorted by confidence...")
                bboxes_sorted = sorted(bboxes, key=lambda b: b[4], reverse=True)
                if bboxes_sorted:
                    valid = [bboxes_sorted[0][:4]]
                    logger.debug(f"    Using highest confidence detection: {bboxes_sorted[0][4]:.3f}")
            
            if not valid:
                logger.debug(f"    No valid detections for '{prompt}'")
                return None
            
            # Use best detection
            bbox = valid[0]
            x1, y1, x2, y2 = bbox
            
            # Calculate center
            center_x = (x1 + x2) / 2
            center_y = (y1 + y2) / 2
            
            # Apply offset to get coordinates in original image space
            final_x = int(center_x + offset[0])
            final_y = int(center_y + offset[1])
            
            logger.info(f"  ✓ Found with prompt '{prompt}' at ({final_x}, {final_y})")
            
            return (final_x, final_y)
            
        except Exception as e:
            logger.error(f"    Detection error: {e}")
            import traceback
            logger.debug(traceback.format_exc())
            return None
    
    def _filter_bboxes(
        self,
        bboxes: List,
        image_size: Tuple[int, int]
    ) -> List:
        """
        Filter out invalid detections.
        Icons should be small, roughly square regions.
        """
        width, height = image_size
        total_area = width * height
        
        valid = []
        
        for bbox in bboxes:
            if len(bbox) < 4:
                continue
                
            x1, y1, x2, y2 = bbox
            
            w = x2 - x1
            h = y2 - y1
            area = w * h
            
            # Icon constraints - more lenient for desktop icons
            min_area = 100  # At least 10x10 pixels (smaller icons)
            max_area = total_area * 0.1  # Max 10% of screen (more lenient)
            
            # Aspect ratio (roughly square, but very lenient)
            aspect = w / h if h > 0 else 0
            is_square = 0.2 < aspect < 5.0  # Very lenient for different icon shapes
            
            # Not fullscreen
            is_fullscreen = (
                x1 < 10 and y1 < 10 and
                abs(x2 - width) < 10 and abs(y2 - height) < 10
            )
            
            # Allow if it's a reasonable size and not fullscreen
            if (min_area < area < max_area and 
                is_square and 
                not is_fullscreen):
                valid.append(bbox)
                logger.debug(f"      Valid icon: area={area}, aspect={aspect:.2f}, bbox=({x1},{y1},{x2},{y2})")
            else:
                logger.debug(f"      Filtered out: area={area}, aspect={aspect:.2f}, fullscreen={is_fullscreen}")
        
        # Sort by size (smaller = more likely icon)
        valid.sort(key=lambda b: (b[2]-b[0]) * (b[3]-b[1]))
        
        return valid
    
    def annotate_screenshot(
        self,
        screenshot_path: str,
        coords: Tuple[int, int],
        output_path: str,
        label: str = "Detected Icon"
    ) -> None:
        """Annotate screenshot with detection."""
        try:
            img = Image.open(screenshot_path)
            draw = ImageDraw.Draw(img)
            
            x, y = coords
            
            # Draw target
            radius = 50
            draw.ellipse(
                [x - radius, y - radius, x + radius, y + radius],
                outline="lime",
                width=5
            )
            
            # Crosshair
            length = 30
            draw.line([x - length, y, x + length, y], fill="lime", width=3)
            draw.line([x, y - length, x, y + length], fill="lime", width=3)
            
            # Label
            try:
                font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 28)
            except:
                try:
                    font = ImageFont.truetype("C:\\Windows\\Fonts\\Arial.ttf", 28)
                except:
                    font = ImageFont.load_default()
            
            text = f"{label}\n({x}, {y})"
            label_pos = (x + 60, y - 40)
            
            # Background
            bbox = draw.textbbox(label_pos, text, font=font)
            padding = 10
            draw.rectangle(
                [bbox[0] - padding, bbox[1] - padding,
                 bbox[2] + padding, bbox[3] + padding],
                fill="lime"
            )
            
            # Text
            draw.text(label_pos, text, fill="black", font=font)
            
            img.save(output_path)
            logger.info(f"✓ Annotated: {output_path}")
            
        except Exception as e:
            logger.error(f"Annotation failed: {e}")
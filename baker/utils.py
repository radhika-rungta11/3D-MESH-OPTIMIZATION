import cv2
import numpy as np

def dilate_texture(image_array, valid_mask, dilation_pixels=4):
    """
    Pads the baked areas out into the empty areas to avoid black seams on polygon edges.
    Uses cv2.inpaint or distance transform based spreading.
    """
    print(f"Dilating texture borders by {dilation_pixels} pixels to prevent seams...")
    
    # Inpaint expects the mask to be 255 where we WANT to paint (so where valid_mask is False)
    inpaint_mask = np.where(valid_mask, 0, 255).astype(np.uint8)
    
    # We only dilate a small margin, not the entire image, to speed things up
    # Create a dilated edge mask
    kernel = np.ones((3,3), np.uint8)
    edge_mask = cv2.dilate(inpaint_mask, kernel, iterations=dilation_pixels)
    # The area we actually want to paint is both: Not Valid AND near the edge
    paint_area = cv2.bitwise_and(inpaint_mask, edge_mask)
    
    # Inpaint using telea
    result = cv2.inpaint(image_array, paint_area, inpaintRadius=dilation_pixels, flags=cv2.INPAINT_TELEA)
    
    # Also we should probably just make the unmapped background something other than black
    # But inpaint usually covers the immediate borders nicely.
    
    return result

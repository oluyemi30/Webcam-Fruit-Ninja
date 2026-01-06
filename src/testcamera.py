import cv2

print("Attempting to open camera...")
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("❌ ERROR: Cannot open camera!")
    print("Check System Preferences → Security & Privacy → Camera")
    exit()

print("✅ Camera opened successfully!")
print("Press 'q' to quit")

while True:
    ret, frame = cap.read()
    if not ret:
        print("❌ Can't receive frame")
        break
    
    frame = cv2.flip(frame, 1)
    cv2.putText(frame, "Camera Test - Press Q", (10, 30), 
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    
    cv2.imshow('Camera Test', frame)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print("✅ Test completed")
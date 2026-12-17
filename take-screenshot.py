import numpy as np
import cv2
import mediapipe as mp
import pyautogui
import imutils

cap = cv2.VideoCapture(0) # Desafio: O que aconteceria se você substituísse o número 0 por 1 em cv2.VideoCapture(0)?

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

hands = mp_hands.Hands(min_detection_confidence=0.8,min_tracking_confidence=0.5)

finger_tips = [8,12,16,20]
thumb_tips = 4 # O polegar é tratado de forma exclusiva pois seu movimento é diferente

while True:
    ret,img = cap.read() # ret = Se houve sucesso ou não na captura da imagem

    img = cv2.flip(img,1) # cv2.flip(img,1) = Vira a imagem espelhada horizontalmente

    h,w,c = img.shape # h = altura (height), w = largura (width) e c = canais de imagem (channels)

    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    results = hands.process(img_rgb)

    if results.multi_hand_landmarks:
        for hand_landmark in results.multi_hand_landmarks:

            lm_list = []

            for id, lm in enumerate(hand_landmark.landmark):
                lm_list.append(lm)

            finger_fold_status = []

            for tip in finger_tips:
                x,y = int(lm_list[tip].x*w),int(lm_list[tip].y*h)

                cv2.circle(img,(x,y),15,(0,0,255),cv2.FILLED)

                if lm_list[tip].x < lm_list[tip-3].x:
                    cv2.circle(img,(x,y),15,(0,255,0),cv2.FILLED)

                    finger_fold_status.append(True)

                else:
                    finger_fold_status.append(False)

                print(finger_fold_status)

            if all(finger_fold_status):
                image = pyautogui.screenshot()

                image = cv2.cvtColor(np.array(image),cv2.COLOR_RGB2BGR)

                cv2.imwrite("in_memory_to_disk.png",image)
                
                pyautogui.screenshot("straight_to_disk.png")

                image = cv2.imread("straight_to_disk.png")

                cv2.imshow("captura",imutils.resize(image,width=600))

            mp_drawing.draw_landmarks(img, hand_landmark,
            mp_hands.HAND_CONNECTIONS, mp_drawing.DrawingSpec((0,0,255),2,2),
            mp_drawing.DrawingSpec((0,255,0),4,2)
            )

    cv2.imshow("desafio", img)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
hands.close()
cv2.destroyAllWindows()
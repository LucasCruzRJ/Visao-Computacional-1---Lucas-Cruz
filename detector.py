import cv2

detector_rostos = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

#Conecta na câmera
conexao = cv2.VideoCapture(0)
#Cria a janela e pega frames contínuos
while True:
    lendo, imagem = conexao.read()
    imagem_cinza = cv2.cvtColor(imagem, cv2.COLOR_BGR2GRAY)

    rosto = detector_rostos.detectMultiScale(imagem_cinza, scaleFactor = 1.1, minNeighbors = 5, minSize = (30,30))
    for (x,y,w,h) in rosto:
        cv2.rectangle(imagem, (x,y), (x+w, y+h), (255,0,0), 4)

    cv2.imshow("Visao Computacional 1 - Lucas Cruz", imagem)
    if not lendo:
        break
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

conexao.release()
cv2.destroyAllWindows()


import pygame
import pymunk
import random
import mediapipe as mp
import cv2
from math import atan2, pi

# Configuración de Pygame
pygame.init()
disp_h = 600
disp_w = 800
display = pygame.display.set_mode((disp_w, disp_h))
clock = pygame.time.Clock()

# Configuración de Pymunk
space = pymunk.Space()
space.gravity = (0, 0)
FPS = 60

# Crear la pelota en el centro de la pantalla
ball_radius = 10
ball_body = pymunk.Body(body_type=pymunk.Body.KINEMATIC)
ball_body.position = (disp_w // 2, disp_h // 2)
ball_shape = pymunk.Circle(ball_body, ball_radius)
ball_shape.elasticity = 0.9
space.add(ball_body, ball_shape)

# Generar laberinto aleatorio
def generate_maze():
    wall_thickness = 5
    cell_size = 40
    maze_w = disp_w // cell_size
    maze_h = disp_h // cell_size

    walls = []
    for x in range(maze_w):
        for y in range(maze_h):
            if random.choice([True, False]):  # Generar paredes verticales
                start = (x * cell_size, y * cell_size)
                end = (x * cell_size, (y + 1) * cell_size)
                wall_body = pymunk.Body(body_type=pymunk.Body.STATIC)
                wall_shape = pymunk.Segment(wall_body, start, end, wall_thickness)
                wall_shape.elasticity = 1
                walls.append(wall_shape)
                space.add(wall_body, wall_shape)
            if random.choice([True, False]):  # Generar paredes horizontales
                start = (x * cell_size, y * cell_size)
                end = ((x + 1) * cell_size, y * cell_size)
                wall_body = pymunk.Body(body_type=pymunk.Body.STATIC)
                wall_shape = pymunk.Segment(wall_body, start, end, wall_thickness)
                wall_shape.elasticity = 1
                walls.append(wall_shape)
                space.add(wall_body, wall_shape)
    return walls

walls = generate_maze()

# MediaPipe configuración
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

# Función para mover y rotar el laberinto basado en la mano
def move_and_rotate_maze(hand_landmarks, display_width, display_height, walls, scale=0.1):
    if hand_landmarks:
        # Coordenadas de la punta del dedo índice y la muñeca
        index_finger_tip = hand_landmarks[8]
        wrist = hand_landmarks[0]
        x = int(index_finger_tip.x * display_width)
        y = int(index_finger_tip.y * display_height)

        # Calcular desplazamiento y reducir velocidad con el factor de escala
        dx = (x - (disp_w // 2)) * scale  # Invertimos el signo de `dx`
        dy = (y - (disp_h // 2)) * scale  # Invertimos el signo de `dy`

        # Calcular ángulo de rotación basado en la inclinación de la mano
        angle = atan2(index_finger_tip.y - wrist.y, index_finger_tip.x - wrist.x)

        # Mover y rotar cada pared del laberinto
        for wall in walls:
            wall.body.position = (wall.body.position[0] + dx, wall.body.position[1] + dy)
            wall.body.angle = angle

            # Limitar movimiento dentro de los bordes
            wall.body.position = (
                max(0, min(wall.body.position[0], disp_w)),
                max(0, min(wall.body.position[1], disp_h))
            )

# Configuración de OpenCV y MediaPipe
cap = cv2.VideoCapture(0)
hands = mp_hands.Hands(min_detection_confidence=0.7, min_tracking_confidence=0.5)

running = True
while running:
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False

    # Captura de cámara
    ret, frame = cap.read()
    if not ret:
        print("Error al acceder a la cámara.")
        break

    frame = cv2.flip(frame, 1)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb_frame)

    # Mover y rotar el laberinto con la mano
    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            move_and_rotate_maze(hand_landmarks.landmark, disp_w, disp_h, walls)

            # Dibujar huesos de la mano
            mp_drawing.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS,
                mp_drawing_styles.get_default_hand_landmarks_style(),
                mp_drawing_styles.get_default_hand_connections_style(),
            )

    # Actualizar física
    space.step(1 / FPS)

    # Dibujar en pantalla
    display.fill((255, 255, 255))
    pygame.draw.circle(display, (0, 0, 255), (disp_w // 2, disp_h // 2), ball_radius)

    # Dibujar paredes del laberinto
    for wall in walls:
        pygame.draw.line(
            display, (0, 0, 0),
            (int(wall.a.x + wall.body.position.x), int(wall.a.y + wall.body.position.y)),
            (int(wall.b.x + wall.body.position.x), int(wall.b.y + wall.body.position.y)),
            5
        )

    pygame.display.flip()
    clock.tick(FPS)

    # Mostrar la ventana de cámara con las manos
    cv2.imshow("MediaPipe Hands", frame)
    if cv2.waitKey(5) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
pygame.quit()

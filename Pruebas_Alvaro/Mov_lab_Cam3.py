import pygame
import random
import pymunk
import mediapipe as mp
import math
import cv2

# Inicializar pygame y pymunk
pygame.init()
ancho, alto = 1600, 800
screen = pygame.display.set_mode((ancho, alto))
clock = pygame.time.Clock()

# Parámetros del laberinto
maze_width, maze_height = 40, 40  # Número de celdas
cell_size = 20  # Tamaño de cada celda
circle_radius = cell_size / 2 - 2  # Radio de la bola
circle_position = [cell_size // 2, cell_size // 2]  # Posición inicial de la bola (centrada en la esquina superior izquierda)

# Inicializar pymunk para la física
space = pymunk.Space()
space.gravity = (0, 0)
FPS = 60

# Generar laberinto
def generate_maze(width, height):
    maze = [[[True, True, True, True] for _ in range(width)] for _ in range(height)]
    visited = [[False for _ in range(width)] for _ in range(height)]

    def carve_passages(x, y):
        visited[y][x] = True
        directions = [(0, -1), (0, 1), (-1, 0), (1, 0)]
        random.shuffle(directions)
        for dx, dy in directions:
            nx, ny = x + dx, y + dy
            if 0 <= nx < width and 0 <= ny < height and not visited[ny][nx]:
                # Eliminar paredes
                if dx == -1:  # Izquierda
                    maze[y][x][3], maze[ny][nx][1] = False, False
                elif dx == 1:  # Derecha
                    maze[y][x][1], maze[ny][nx][3] = False, False
                elif dy == -1:  # Arriba
                    maze[y][x][0], maze[ny][nx][2] = False, False
                elif dy == 1:  # Abajo
                    maze[y][x][2], maze[ny][nx][0] = False, False
                carve_passages(nx, ny)

    carve_passages(0, 0)
    return maze

maze = generate_maze(maze_width, maze_height)

# Dibujar laberinto
def draw_maze(screen, maze, offset_x, offset_y, rotation_angle=0):
    for y, row in enumerate(maze):
        for x, cell in enumerate(row):
            px, py = x * cell_size + offset_x, y * cell_size + offset_y
            if cell[0]:  # Pared superior
                pygame.draw.line(screen, (0, 0, 0), (px, py), (px + cell_size, py), 2)
            if cell[1]:  # Pared derecha
                pygame.draw.line(screen, (0, 0, 0), (px + cell_size, py), (px + cell_size, py + cell_size), 2)
            if cell[2]:  # Pared inferior
                pygame.draw.line(screen, (0, 0, 0), (px, py + cell_size), (px + cell_size, py + cell_size), 2)
            if cell[3]:  # Pared izquierda
                pygame.draw.line(screen, (0, 0, 0), (px, py), (px, py + cell_size), 2)

    # Dibujar el inicio (verde)
    pygame.draw.rect(screen, (0, 255, 0), (offset_x, offset_y, cell_size, cell_size))

    # Dibujar el final (rojo)
    pygame.draw.rect(
        screen,
        (255, 0, 0),
        (offset_x + (maze_width - 1) * cell_size, offset_y + (maze_height - 1) * cell_size, cell_size, cell_size)
    )

    # Rotar el laberinto si es necesario
    if rotation_angle != 0:
        center = (offset_x + (maze_width * cell_size) // 2, offset_y + (maze_height * cell_size) // 2)
        screen.fill((255, 255, 255))
        screen.blit(pygame.transform.rotate(screen, rotation_angle), (0, 0))
        
# Inicializar mediapipe para el seguimiento de la mano
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

# Variables de control
angle = 0  # Ángulo de rotación
offset_x = (ancho - maze_width * cell_size) // 2
offset_y = (alto - maze_height * cell_size) // 2
circle_position = [cell_size // 2, cell_size // 2]  # Restablecer la posición de la bola


# Configuración de OpenCV y MediaPipe
cap = cv2.VideoCapture(0)
hands = mp_hands.Hands(min_detection_confidence=0.7, min_tracking_confidence=0.5)

# Bucle principal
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

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            # Obtener las posiciones de los dedos
            x1, y1 = hand_landmarks.landmark[mp_hands.HandLandmark.INDEX_FINGER_TIP].x, hand_landmarks.landmark[mp_hands.HandLandmark.INDEX_FINGER_TIP].y
            x2, y2 = hand_landmarks.landmark[mp_hands.HandLandmark.PINKY_TIP].x, hand_landmarks.landmark[mp_hands.HandLandmark.PINKY_TIP].y

            # Calcular la distancia entre el índice y el meñique para mover la bola
            distance = math.sqrt((x2 - x1)**2 + (y2 - y1)**2)

            # Mover la bola hacia arriba o hacia abajo
            if distance > 0.2:  # Threshold para determinar el movimiento
                circle_position[1] += 1
            else:
                circle_position[1] -= 1

    # Actualizar física
    space.step(1 / FPS)

    # Dibujar el laberinto
    screen.fill((255, 255, 255))
    draw_maze(screen, maze, offset_x, offset_y, rotation_angle=angle)

    # Dibujar la bola
    pygame.draw.circle(screen, (0, 0, 255), [circle_position[0] + offset_x, circle_position[1] + offset_y], circle_radius)

    pygame.display.flip()
    clock.tick(FPS)

    # Mostrar la ventana de cámara con las manos
    cv2.imshow("MediaPipe Hands", frame)
    if cv2.waitKey(5) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
pygame.quit()

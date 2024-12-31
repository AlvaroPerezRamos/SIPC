import pygame
import random
import math
import cv2
import time
import mediapipe as mp
import numpy as np

# Configuración del modelo de MediaPipe
model_path = 'hand_landmarker.task'

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
HandLandmarkerResult = mp.tasks.vision.HandLandmarkerResult
VisionRunningMode = mp.tasks.vision.RunningMode
detection_result = None

# Función para obtener el resultado de la detección
def get_result(result: HandLandmarkerResult, output_image: mp.Image, timestamp_ms: int):
    global detection_result
    detection_result = result

# Función para calcular el ángulo entre el vector del meñique y el indice
def calculate_rotation_angle(landmarks):
    pinky = landmarks[17]  # Meñique
    point = landmarks[5]   # Indice

    # diferencisr derecha e izquierda
    if pinky.x > point.x:
        vector_x = pinky.x - point.x
        vector_y = pinky.y - point.y
    else:
        vector_x = point.x - pinky.x
        vector_y = point.y - pinky.y

    # Calcular el ángulo con respecto al eje X
    angle = math.atan2(vector_y, vector_x)
    return angle

# Función para dibujar los puntos de la mano en la imagen
def draw_landmarks_on_image(rgb_image, detection_result):
    annotated_image = np.copy(rgb_image)

    for hand_landmarks in detection_result.hand_landmarks:
        for landmark in hand_landmarks:
            x = int(landmark.x * annotated_image.shape[1])
            y = int(landmark.y * annotated_image.shape[0])
            cv2.circle(annotated_image, (x, y), 5, (0, 255, 0), -1)

        # Conectar los puntos de referencia de la mano
        for connection in mp.solutions.hands.HAND_CONNECTIONS:
            start_idx, end_idx = connection
            start = hand_landmarks[start_idx]
            end = hand_landmarks[end_idx]
            start_point = (int(start.x * annotated_image.shape[1]), int(start.y * annotated_image.shape[0]))
            end_point = (int(end.x * annotated_image.shape[1]), int(end.y * annotated_image.shape[0]))
            cv2.line(annotated_image, start_point, end_point, (255, 0, 0), 2)

    return annotated_image

# Clase Ball para manejar la pelota
class Ball:
    def __init__(self, x, y, radius):
        self.x = x
        self.y = y
        self.radius = radius
        self.velocity = [0, 0]  # Velocidad en [x, y]
        self.gravity = 0.5  # Aceleración por gravedad
        self.friction = 1  # Fricción para reducir velocidad

    # Mover la pelota y verificar colisiones
    def move(self, walls, gravity_angle):
        # Aplicar gravedad según la inclinación del laberinto
        self.velocity[0] += self.gravity * math.sin(gravity_angle)
        self.velocity[1] += self.gravity * math.cos(gravity_angle)

        # Aplicar fricción
        self.velocity[0] *= self.friction
        self.velocity[1] *= self.friction

        # Calcular nueva posición
        new_x = self.x + self.velocity[0]
        new_y = self.y + self.velocity[1]

        # Verificar colisiones con las paredes
        for wall in walls:
            if self.collides_with_wall((new_x, new_y), wall):
                # comprobar cual compoentes x oy es la que choca 
                if self.collides_with_wall((new_x, self.y), wall):
                    self.velocity[0] = 0
                if self.collides_with_wall((self.x, new_y), wall):
                    self.velocity[1] = 0
                return
            

        # Actualizar posición
        self.x = new_x
        self.y = new_y

    # Verificar si la pelota colisiona con una pared
    def collides_with_wall(self, new_position, wall):
        px, py = new_position
        ax, ay = wall[0]
        bx, by = wall[1]

        # Proyección del punto sobre la línea del muro
        wall_length = math.hypot(bx - ax, by - ay)
        if wall_length == 0:
            return False

        t = max(0, min(1, ((px - ax) * (bx - ax) + (py - ay) * (by - ay)) / (wall_length ** 2)))
        nearest_x = ax + t * (bx - ax)
        nearest_y = ay + t * (by - ay)

        # Distancia entre el punto y la proyección
        distance = math.hypot(px - nearest_x, py - nearest_y)
        return distance <= self.radius
    
    # Rotar la posición de la pelota alrededor del centro del laberinto
    def rotate_with_maze(self, cx, cy, cos_theta, sin_theta):
        translated_x = self.x - cx
        translated_y = self.y - cy
        rotated_x = translated_x * cos_theta - translated_y * sin_theta
        rotated_y = translated_x * sin_theta + translated_y * cos_theta
        self.x = rotated_x + cx
        self.y = rotated_y + cy

    def draw(self, screen):
        pygame.draw.circle(screen, (0, 0, 255), (int(self.x), int(self.y)), self.radius)

# Clase Laberinto
class Laberinto:
    def __init__(self, maze_data, cell_size, offset_x, offset_y):
        self.maze_data = maze_data
        self.cell_size = cell_size
        self.offset_x = offset_x
        self.offset_y = offset_y
        self.rotation_angle = 0
        self.walls = []
        self.start = (offset_x + cell_size // 2, offset_y + cell_size // 2)
        self.end = (
            offset_x + (len(maze_data[0]) - 1) * cell_size + cell_size // 2,
            offset_y + (len(maze_data) - 1) * cell_size + cell_size // 2
        )
        self.create_walls()

    # Crear las paredes del laberinto
    def create_walls(self):
        self.walls.clear()
        for y, row in enumerate(self.maze_data):
            for x, cell in enumerate(row):
                px, py = x * self.cell_size + self.offset_x, y * self.cell_size + self.offset_y
                if cell[0]:
                    self.walls.append(((px, py), (px + self.cell_size, py)))
                if cell[1]:
                    self.walls.append(((px + self.cell_size, py), (px + self.cell_size, py + self.cell_size)))
                if cell[2]:
                    self.walls.append(((px + self.cell_size, py + self.cell_size), (px, py + self.cell_size)))
                if cell[3]:
                    self.walls.append(((px, py + self.cell_size), (px, py)))

    # Rotar las paredes del laberinto
    def rotate(self):
        cx = self.offset_x + len(self.maze_data[0]) * self.cell_size / 2
        cy = self.offset_y + len(self.maze_data) * self.cell_size / 2
        cos_theta = math.cos(self.rotation_angle)
        sin_theta = math.sin(self.rotation_angle)

        def rotate_point(point):
            px, py = point
            translated_x = px - cx
            translated_y = py - cy
            rotated_x = translated_x * cos_theta - translated_y * sin_theta
            rotated_y = translated_x * sin_theta + translated_y * cos_theta
            return rotated_x + cx, rotated_y + cy

        self.walls = [(rotate_point(wall[0]), rotate_point(wall[1])) for wall in self.walls]
        self.start = rotate_point(self.start)
        self.end = rotate_point(self.end)

    def draw(self, screen):
        # Dibujar inicio y fin
        pygame.draw.circle(screen, (0, 255, 0), (int(self.start[0]), int(self.start[1])), self.cell_size // 2)  # Inicio
        pygame.draw.circle(screen, (255, 0, 0), (int(self.end[0]), int(self.end[1])), self.cell_size // 2) # Fin

        for wall in self.walls:
            pygame.draw.line(screen, (0, 0, 0), wall[0], wall[1], 2)

# Generar laberinto
def generate_maze(width, height):
    maze = [[[True, True, True, True] for _ in range(width)] for _ in range(height)]
    visited = [[False for _ in range(width)] for _ in range(height)]

    # Función recursiva para crear el laberinto
    def carve_passages(x, y):
        visited[y][x] = True
        directions = [(0, -1), (0, 1), (-1, 0), (1, 0)]
        # Mezclar direcciones aleatoriamente
        random.shuffle(directions)
        for dx, dy in directions:
            nx, ny = x + dx, y + dy
            # Verificar si la celda vecina es válida y no ha sido visitada
            if 0 <= nx < width and 0 <= ny < height and not visited[ny][nx]:
                if dx == -1:
                    # Eliminar pared izquierda de la celda actual y derecha de la celda vecina
                    maze[y][x][3], maze[ny][nx][1] = False, False
                elif dx == 1:
                    maze[y][x][1], maze[ny][nx][3] = False, False
                elif dy == -1:
                    maze[y][x][0], maze[ny][nx][2] = False, False
                elif dy == 1:
                    maze[y][x][2], maze[ny][nx][0] = False, False
                carve_passages(nx, ny)

    carve_passages(0, 0)
    return maze


# Configuración de Pygame
pygame.init()
ancho, alto = 800, 800
screen = pygame.display.set_mode((ancho, alto))
clock = pygame.time.Clock()

# Parámetros del laberinto
maze_width, maze_height = 20, 20
cell_size = 30
offset_x = (ancho - maze_width * cell_size) // 2
offset_y = (alto - maze_height * cell_size) // 2
maze_data = generate_maze(maze_width, maze_height)

# Crear laberinto y pelota
laberinto = Laberinto(maze_data, cell_size, offset_x, offset_y)
ball = Ball(offset_x + cell_size // 2, offset_y + cell_size // 2, cell_size // 4)

# Configuración de MediaPipe con la nueva configuración
options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=model_path),
    running_mode=VisionRunningMode.LIVE_STREAM,
    result_callback=get_result
)

# Función para iniciar el proceso de detección con MediaPipe
with HandLandmarker.create_from_options(options) as landmarker:
    cap = cv2.VideoCapture(0)
    running = True
    while running:
      for event in pygame.event.get():
          if event.type == pygame.QUIT:
              running = False

      success, image = cap.read()
      if not success:
          print("Ignoring empty camera frame.")
          continue
      
      # Procesar la imagen con MediaPipe
      image = cv2.flip(image, 1)
      mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image)
      frame_timestamp_ms = int(time.time() * 1000)
      landmarker.detect_async(mp_image, frame_timestamp_ms)
      
      # Actualizar la rotación del laberinto
      if detection_result and detection_result.hand_landmarks:
        image = draw_landmarks_on_image(mp_image.numpy_view(), detection_result)
        if len(detection_result.hand_landmarks) > 0:
            landmarks = detection_result.hand_landmarks[0]
        # Calcular el nuevo ángulo basado en la posición de la mano
        new_rotation_angle = calculate_rotation_angle(detection_result.hand_landmarks[0])
        # Limitar el ángulo acumulado para evitar rotaciones excesivas
        laberinto.rotation_angle = max(min(new_rotation_angle, math.pi / 4), -math.pi / 4)
        # Aplicar la rotación al laberinto
        laberinto.rotate()
        # La palota sigue la rotación del laberinto
        ball.rotate_with_maze(offset_x + maze_width * cell_size / 2, offset_y + maze_height * cell_size / 2, math.cos(laberinto.rotation_angle), math.sin(laberinto.rotation_angle))
    
      # Actualizar la posición de la pelota
      ball.move(laberinto.walls, laberinto.rotation_angle)

      # Dibujar
      screen.fill((255, 255, 255))
      laberinto.draw(screen)
      ball.draw(screen)
      pygame.display.flip()
      clock.tick(60)
      
      # Mostrar el feed de la cámara con MediaPipe
      cv2.imshow('MediaPipe Hands', image)
      if cv2.waitKey(5) & 0xFF == 27:
          break

cap.release()
cv2.destroyAllWindows()
pygame.quit()


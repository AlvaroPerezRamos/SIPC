import pygame
import random
import math
import cv2
import time
import numpy as np
import mediapipe as mp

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


# Clase Ball para manejar la pelota en el laberinto
class Ball:
    def __init__(self, x, y, radius):
        self.x = x
        self.y = y
        self.radius = radius
        self.vx = 0
        self.vy = 0
        self.gravity = 1

    def move(self, walls, gravity_angle):
        # Aplicar gravedad basada en el ángulo del laberinto
        self.vx += self.gravity * math.sin(gravity_angle)
        self.vy += self.gravity * math.cos(gravity_angle)

        new_x = self.x + self.vx
        new_y = self.y + self.vy

        # Verificar colisiones con las paredes
        for wall in walls:
            if self.collides_with_wall((new_x, new_y), wall):
                self.vx = 0
                self.vy = 0
                return  # No permitir el movimiento si hay colisión

        self.x = new_x
        self.y = new_y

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

    def rotate_with_maze(self, cx, cy, cos_theta, sin_theta):
        # Rotar la posición de la pelota alrededor del centro del laberinto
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
        for wall in self.walls:
            pygame.draw.line(screen, (0, 0, 0), wall[0], wall[1], 2)

        # Dibujar inicio y fin
        pygame.draw.circle(screen, (0, 255, 0), (int(self.start[0]), int(self.start[1])), 10)  # Inicio
        pygame.draw.circle(screen, (255, 0, 0), (int(self.end[0]), int(self.end[1])), 10)  # Fin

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
                if dx == -1:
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
maze_width, maze_height = 10, 10
cell_size = 50
offset_x = (ancho - maze_width * cell_size) // 2
offset_y = (alto - maze_height * cell_size) // 2
maze_data = generate_maze(maze_width, maze_height)

# Crear laberinto y pelota
laberinto = Laberinto(maze_data, cell_size, offset_x, offset_y)
ball = Ball(offset_x + cell_size // 2, offset_y + cell_size // 2, cell_size // 4)

# Configuración de MediaPipe
options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=model_path),
    running_mode=VisionRunningMode.LIVE_STREAM,
    result_callback=get_result
)

# Bucle principal
with HandLandmarker.create_from_options(options) as landmarker:
    cap = cv2.VideoCapture(0)
    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False

        # image = cv2.flip(image, 1)
        # mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image)
        # frame_timestamp_ms = int(time.time() * 1000)
        # landmarker.detect_async(mp_image, frame_timestamp_ms)

        keys = pygame.key.get_pressed()
        if keys[pygame.K_LEFT]:
            ball.vx = -2
        elif keys[pygame.K_RIGHT]:
            ball.vx = 2
        else:
            ball.vx = 0

        if keys[pygame.K_UP]:
            ball.vy = -2
        elif keys[pygame.K_DOWN]:
            ball.vy = 2
        else:
            ball.vy = 0

        # Rotar el laberinto
        if keys[pygame.K_a]:
            laberinto.rotation_angle -= 0.001
            laberinto.rotate()
            # La palota sigue la rotación del laberinto
            ball.rotate_with_maze(offset_x + maze_width * cell_size / 2, offset_y + maze_height * cell_size / 2, math.cos(laberinto.rotation_angle), math.sin(laberinto.rotation_angle))
        else :
            laberinto.rotation_angle = 0
        if keys[pygame.K_d]:
            laberinto.rotation_angle += 0.001
            laberinto.rotate()
            # La palota sigue la rotación del laberinto
            ball.rotate_with_maze(offset_x + maze_width * cell_size / 2, offset_y + maze_height * cell_size / 2, math.cos(laberinto.rotation_angle), math.sin(laberinto.rotation_angle))
        else :
            laberinto.rotation_angle = 0

        # Actualizar la posición de la pelota
        ball.move(laberinto.walls, laberinto.rotation_angle)

        # Dibujar
        screen.fill((255, 255, 255))
        laberinto.draw(screen)
        ball.draw(screen)
        pygame.display.flip()
        clock.tick(60)

        # cv2.imshow('MediaPipe Hands', image)
        # if cv2.waitKey(5) & 0xFF == 27:
        #         break

cap.release()
cv2.destroyAllWindows()
pygame.quit()
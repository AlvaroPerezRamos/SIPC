import pygame
import pymunk

# Configuración de Pygame
pygame.init()
disp_h = 8000
disp_w = 800
display = pygame.display.set_mode((disp_w,disp_h))
clock = pygame.time.Clock()

# Configuración de Pymunk
space = pymunk.Space()
# space.gravity = (100,-500)

FPS = 60

# Body y shape de la pelota
body = pymunk.Body()
body.position = (29,29)
shape = pymunk.Circle(body, 10) 
shape.density = 1 # Con la densidad, y a través del radio, pymunk calcula la masa
shape.elasticity = 1
space.add(body,shape)

# Body y shape del suelo
segment_body = pymunk.Body(body_type=pymunk.Body.STATIC)
segment_shape = pymunk.Segment(segment_body, (0,0),(disp_w,0),5)
segment_shape.elasticity = 1
space.add(segment_body, segment_shape)

segment_body2 = pymunk.Body(body_type=pymunk.Body.STATIC)
segment_shape2 = pymunk.Segment(segment_body2, (0,disp_h),(disp_w,disp_h),5)
segment_shape2.elasticity = 1
space.add(segment_body2, segment_shape2)

segment_body3 = pymunk.Body(body_type=pymunk.Body.STATIC)
segment_shape3 = pymunk.Segment(segment_body3, (0,0),(0,disp_h),5)
segment_shape3.elasticity = 1
space.add(segment_body3, segment_shape3)

segment_body4 = pymunk.Body(body_type=pymunk.Body.STATIC)
segment_shape4 = pymunk.Segment(segment_body4, (disp_w,0),(disp_w,disp_h),5)
segment_shape4.elasticity = 1
space.add(segment_body4, segment_shape4)

running = True
while running:
  
  for event in pygame.event.get():
    if event.type == pygame.QUIT:
      running = False
  
  display.fill ((255,255,255))
  pygame.draw.circle(display, (255,0,0), (int(body.position.x), disp_h - int(body.position.y)), int(shape.radius))
  pygame.draw.line(display, (0,0,255),(0,disp_h-5),(disp_w,disp_h-5),9) # base
  pygame.draw.line(display, (0,0,255),(0,4),(disp_w,4),9) # techo
  pygame.draw.line(display, (0,0,255),(4,0),(4,disp_h),9) # izquierda
  pygame.draw.line(display, (0,0,255),(disp_w-5,0),(disp_w-5,disp_h),9) # derecha

  # Obstaculos
  pygame.draw.line(display, (200,0,255),(50,200),(50,disp_h),9) # izquierda color pos_1, pos_2 Size pos_n = (X,Y)

  pygame.display.flip()
  clock.tick(FPS)

  space.step(1/FPS)

pygame.quit()

import pygame
from network import guess
import os

# initialise pygame
pygame.init()

# global constants
WIDTH, HEIGHT = 280, 280
NEURONS = 784
FPS = 60
RADIUS = 1.5
BRUSH_RATE = 1.2
BACKGROUND_COLOR = (255, 255, 255)

WIN = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("Digit Demo")

matrix = []

for y in range(HEIGHT // 10):
    matrix.append([])
    for x in range(WIDTH // 10):
        matrix[y].append(0)

def clear():
    for i in range(WIDTH // 10):
        for j in range(HEIGHT // 10):
            matrix[i][j] = 0

def handle_submit():
    os.system('cls' if os.name == 'nt' else 'clear')
    print(f"The digit drawn, is: {guess(matrix)}")
    clear()

# drawing the 28 x 28 pixels with their appropriate grayscale colors.
def draw(window):
    window.fill(BACKGROUND_COLOR)

    # linear blur to replicate the mnist data
    if pygame.mouse.get_pressed()[0]:
        mouse_x, mouse_y = pygame.mouse.get_pos()[0], pygame.mouse.get_pos()[1]
        pixel_x, pixel_y = mouse_x // 10, mouse_y // 10
        for dx in range(-1, 2):
            for dy in range(-1, 2):
                nx, ny = pixel_x + dx, pixel_y + dy
                if 0 <= nx < WIDTH // 10 and 0 <= ny < HEIGHT // 10:
                    dist = (dx ** 2 + dy ** 2) ** 0.5
                    strength = max(0, 1 - dist / RADIUS)
                    matrix[ny][nx] = min(1, matrix[ny][nx] + strength * BRUSH_RATE)

    for i, row in enumerate(matrix):
        for j, pixel in enumerate(row):
            pygame.draw.rect(window, (int(pixel * 255), int(pixel * 255), int(pixel * 255)), (j * 10, i * 10, 10, 10))

    pygame.display.update()

def main():
    run = True
    clock = pygame.time.Clock()

    while run:
        clock.tick(FPS)
        draw(WIN)

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                run = False
                break
            
            if event.type == pygame.KEYDOWN and event.key == pygame.K_c:
                clear()

            if event.type == pygame.KEYDOWN and event.key == pygame.K_RETURN:
                handle_submit()

    pygame.quit()

if __name__ == '__main__':
    main()

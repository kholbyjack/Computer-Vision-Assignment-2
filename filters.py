import cv2 as cv
import numpy as np

# global array definitions
x_array3 = np.array([[-1, 0, 1], 
                    [-2, 0, 2],
                    [-1, 0, 1]], dtype=np.float64)

y_array3 = np.array([[-1, -2, -1],
                     [0, 0, 0],
                     [1, 2, 1]], dtype=np.float64)

x_array5 = np.array([[-1, -2, 0, 2, 1], 
                     [-2, -3, 0, 3, 2],
                     [-3, -4, 0, 4, 3],
                     [-2, -3, 0, 3, 2],
                     [-1, -2, 0, 2, 1]], dtype=np.float64)

y_array5 = np.array([[-1, -2, -3, -2, -1],
                     [-2, -3, -4, -3, -2],
                     [0, 0, 0, 0, 0],
                     [2, 3, 4, 3, 2],
                     [1, 2, 3, 2, 1]], dtype=np.float64)


# ******implementations of filters******
# ---box filter without opencv
# go through whole image with a window and averge the values, assign it to the middle of the window
def boxfilter(image):
    [rows, columns, channels] = np.shape(image)
    box_image3 = np.zeros(shape=(rows, columns), dtype="uint8")
    box_image5 = np.zeros(shape=(rows, columns), dtype="uint8")
    num3 = 3 // 2
    num5 = 5 // 2
    for j in range(num3, columns-num3):
        for i in range(num3, rows-num3):
            box_image3[i+1, j+1] = np.sum(image[i-num3:i+num3+1, j-num3:j+num3+1])/9   #assign the middle of the window to the average
    
    for j in range(num5, columns-num5):
        for i in range(num5, rows-num5):
            box_image5[i+1, j+1] = np.sum(image[i-num5:i+num5+1, j-num5:j+num5+1])/25   #assign the middle of the window to the average

    return box_image3, box_image5
    

# ---opencv box filter
def open_boxfilter(image):
    blurred_image3 = cv.boxFilter(image, ddepth=-1, ksize=(3, 3))
    blurred_image5 = cv.boxFilter(image, ddepth=-1, ksize=(5, 5))
    return blurred_image3, blurred_image5


# ---x axis sobel filter without opencv
# multiply all values by horizontal kernel
def x_sobel(image):
    # make the image grayscale
    image = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    # rows and columns
    [rows, columns] = np.shape(image)

    x_sobel3 = np.zeros(shape=(rows, columns), dtype="uint8")
    x_sobel5 = np.zeros(shape=(rows, columns), dtype="uint8")
    # for loops for convolution
    num3 = 3 // 2
    num5 = 5 // 2 
    for j in range(num3, columns-num3):
        for i in range(num3, rows-num3):
            x_sobel3[i+1, j+1] = np.sum(np.multiply(x_array3, image[i-num3:i+num3+1, j-num3:j+num3+1]))

    for j in range(num5, columns-num5):
        for i in range(num5, rows-num5):
            x_sobel5[i+1, j+1] = np.sum(np.multiply(x_array5, image[i-num5:i+num5+1, j-num5:j+num5+1]))

    return x_sobel3, x_sobel5


# ---y axis sobel without opencv
# multiply all values by vertical kernel
def y_sobel(image):
    # make the image grayscale
    image = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    # rows and columns
    [rows, columns] = np.shape(image)

    y_sobel3 = np.zeros(shape=(rows, columns), dtype="uint8")
    y_sobel5 = np.zeros(shape=(rows, columns), dtype="uint8")
    # for loops for convolution
    num3 = 3 // 2
    num5 = 5 // 2 
    for j in range(num3, columns-num3):
        for i in range(num3, rows-num3):
            y_sobel3[i+1, j+1] = np.sum(np.multiply(y_array3, image[i-num3:i+num3+1, j-num3:j+num3+1]))

    for j in range(num5, columns-num5):
        for i in range(num5, rows-num5):
            y_sobel5[i+1, j+1] = np.sum(np.multiply(y_array5, image[i-num5:i+num5+1, j-num5:j+num5+1]))

    return y_sobel3, y_sobel5


# ---sobel with x and y
# square root the sum of the squares of x and y sobels
def xy_sobel(image):
     # make the image grayscale
    image = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    # rows and columns
    [rows, columns] = np.shape(image)

    xy_sobel3 = np.zeros(shape=(rows, columns), dtype="uint8")
    xy_sobel5 = np.zeros(shape=(rows, columns), dtype="uint8")

    # go through all values limited by padding and compute the square root of the sum of the squares
    # of the x and y values
    num3 = 3 // 2
    num5 = 5 // 2 
    for j in range(num3, columns-num3):
        for i in range(num3, rows-num3):
            x_sob3 = np.sum(np.multiply(x_array3, image[i-num3:i+num3+1, j-num3:j+num3+1]))
            y_sob3 = np.sum(np.multiply(y_array3, image[i-num3:i+num3+1, j-num3:j+num3+1]))
            xy_sobel3[i+1, j+1] = np.sqrt(x_sob3**2 + y_sob3**2)

    for j in range(num5, columns-num5):
        for i in range(num5, rows-num5):
            x_sob5 = np.sum(np.multiply(x_array5, image[i-num5:i+num5+1, j-num5:j+num5+1]))
            y_sob5 = np.sum(np.multiply(y_array5, image[i-num5:i+num5+1, j-num5:j+num5+1]))
            xy_sobel5[i+1, j+1] = np.sqrt(x_sob5**2 + y_sob5**2)

    return xy_sobel3, xy_sobel5


# ---opencv x and y sobel
def xy_sobel_open(image):
    # add the absolute values of the x and y sobels to get the xy value
    gimage3 = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    x_sobel3 = cv.Sobel(gimage3, ddepth=cv.CV_64F, dx=1, dy=0, ksize=3)
    y_sobel3 = cv.Sobel(gimage3, ddepth=cv.CV_64F, dx=0, dy=1, ksize=3)
    xy_sobel3 = cv.convertScaleAbs(x_sobel3) + cv.convertScaleAbs(y_sobel3)

    gimage5 = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    x_sobel5 = cv.Sobel(gimage5, ddepth=cv.CV_64F, dx=1, dy=0, ksize=5)
    y_sobel5 = cv.Sobel(gimage5, ddepth=cv.CV_64F, dx=0, dy=1, ksize=5)
    xy_sobel5 = cv.convertScaleAbs(x_sobel5) + cv.convertScaleAbs(y_sobel5) 
    return xy_sobel3, xy_sobel5


# ---opencv gaussian
def gaussian(image):
    gaussian_image3 = cv.GaussianBlur(image, (3, 3), 0)
    gaussian_image5 = cv.GaussianBlur(image, (5, 5), 0)
    return gaussian_image3, gaussian_image5


def main():
    # getting images
    dog_img = cv.imread('dog.bmp')
    bike_img = cv.imread('bicycle.bmp')
    image = dog_img

    # error handling
    if dog_img is None:
        print('Dog image does not exist.')
        exit(0)

    if bike_img is None:
        print('Bike image does not exist.')
        exit(0)
    
    # options list
    print("*****Image Options*****\n1.) Unfiltered Dog\n2.) Custom Box Filter\n3.) OpenCV Box Filter\n4.) Custom XSobel")
    print("5.) Custom YSobel\n6.) Custom XYSobel\n7.) OpenCV XY Sobel\n8.) Gaussian Filter")
    
    # user input
    # first select dog or bike
    # then select the edits to be made to the image
    chosen_image = input("Enter 1 for dog.bmp or 2 for bike.bmp: ")
    choice = input("Enter the number of the image you wish to display: ")

    if chosen_image == "1":
        image = dog_img
    elif chosen_image == "2":
        image = bike_img
    else:
        print("Invalid Entry. Enter 1 for the dog or 2 for the bike.")

    if choice == "1":
        cv.namedWindow("Unfiltered", cv.WINDOW_AUTOSIZE)
        cv.imshow("Unfiltered", image)
    elif choice == "2":
        box3, box5 = boxfilter(image)
        cv.namedWindow("Box Filter 3x3", cv.WINDOW_AUTOSIZE)
        cv.imshow("Box Filter 3x3", box3)
        cv.namedWindow("Box Filter 5x5", cv.WINDOW_AUTOSIZE)
        cv.imshow("Box Filter 5x5", box5)
    elif choice == "3":
        # opencv box filters
        openblurred_dog3, openblurred_dog5 = open_boxfilter(image)
        # display_image("Dog OpenCV Box Filter", openblurred_dog)
        cv.namedWindow("OpenCV Box Filter 3x3", cv.WINDOW_AUTOSIZE)
        cv.imshow("OpenCV Box Filter 3x3", openblurred_dog3)
        cv.namedWindow("OpenCV Box Filter 5x5", cv.WINDOW_AUTOSIZE)
        cv.imshow("OpenCV Box Filter 5x5", openblurred_dog5)
    elif choice == "4":
        x_sobel3, x_sobel5 = x_sobel(image)
        cv.namedWindow("XSobel Filter 3x3", cv.WINDOW_AUTOSIZE)
        cv.imshow("XSobel Filter 3x3", x_sobel3)
        cv.namedWindow("XSobel Filter 5x5", cv.WINDOW_AUTOSIZE)
        cv.imshow("XSobel Filter 5x5", x_sobel5)
    elif choice == "5":
        y_sobel3, y_sobel5 = y_sobel(image)
        cv.namedWindow("YSobel Filter 3x3", cv.WINDOW_AUTOSIZE)
        cv.imshow("YSobel Filter 3x3", y_sobel3)
        cv.namedWindow("YSobel Filter 5x5", cv.WINDOW_AUTOSIZE)
        cv.imshow("YSobel Filter 5x5", y_sobel5)
    elif choice == "6":
        xy_sobel3, xy_sobel5 = xy_sobel(image)
        cv.namedWindow("XYSobel Filter 3x3", cv.WINDOW_AUTOSIZE)
        cv.imshow("XYSobel Filter 3x3", xy_sobel3)
        cv.namedWindow("XYSobel Filter 5x5", cv.WINDOW_AUTOSIZE)
        cv.imshow("XYSobel Filter 5x5", xy_sobel5)
    elif choice == "7":
        open_sobel3, open_sobel5 = xy_sobel_open(image)
        cv.namedWindow("OpenCV Sobel Filter 3x3", cv.WINDOW_AUTOSIZE)
        cv.imshow("OpenCV Sobel Filter 3x3", open_sobel3)
        cv.namedWindow("OpenCV Sobel Filter 5x5", cv.WINDOW_AUTOSIZE)
        cv.imshow("OpenCV Sobel Filter 5x5", open_sobel5)
    elif choice == "8":
        gaussian3, gaussian5 = gaussian(image)
        cv.namedWindow("Gaussian Filter 3x3", cv.WINDOW_AUTOSIZE)
        cv.imshow("Gaussian Filter 3x3", gaussian3)
        cv.namedWindow("Gaussian Filter 5x5", cv.WINDOW_AUTOSIZE)
        cv.imshow("Gaussian Filter 5x5", gaussian5)
    else:
        print("Invalid Entry. Enter an integer from 1 - 8 to display an image.")

    # wait for the user to hit a key to end the program
    cv.waitKey(0)
    cv.destroyAllWindows()
    


if __name__ == "__main__":
    main()
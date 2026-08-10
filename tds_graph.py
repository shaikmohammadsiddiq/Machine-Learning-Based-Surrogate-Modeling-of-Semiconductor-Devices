import serial
import matplotlib.pyplot as plt

# Change COM port according to your system
ser = serial.Serial('COM3', 9600)

x = []
y = []

plt.ion()

count = 0

while True:
    line = ser.readline().decode().strip()

    try:
        tds = float(line)

        x.append(count)
        y.append(tds)

        plt.clf()
        plt.plot(x, y, marker='o')
        plt.xlabel("Time")
        plt.ylabel("TDS (ppm)")
        plt.title("Water Quality Monitoring - TDS Graph")
        plt.pause(0.1)

        count += 1

    except:
        pass
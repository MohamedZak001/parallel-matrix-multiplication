CXX = mpic++
CXXFLAGS = -std=c++11 -Wall -Wextra -O2
TARGET = main
SOURCE = main.cpp

all: $(TARGET)

$(TARGET): $(SOURCE)
	$(CXX) $(CXXFLAGS) -o $(TARGET) $(SOURCE)

clean:
	rm -f $(TARGET)

run: $(TARGET)
	mpirun -np 2 ./$(TARGET)

run4: $(TARGET)
	mpirun -np 4 ./$(TARGET)

.PHONY: all clean run run4


CC = gcc
CFLAGS = -Wall -O2

TARGET = mnist
SRC_DIR = src
SRCS = $(SRC_DIR)/mnist_cnn.c
OBJS = $(SRCS:.c=.o)

.PHONY: all clean
all: $(TARGET)

$(TARGET): $(OBJS)
	$(CC) $(CFLAGS) -o $@ $^
	
$(SRC_DIR)/%.o: $(SRC_DIR)/%.c
	$(CC) $(CFLAGS) -c -o $@ $<

clean: 
	rm -f $(OBJS) $(TARGET)
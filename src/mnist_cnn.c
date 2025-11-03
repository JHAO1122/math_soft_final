#include <stdio.h>
#include <stdlib.h>
#include <assert.h>
#include <stdint.h>
#include <string.h>

uint32_t read_big_endian(FILE *fp);
uint8_t** read_mnist_images(const char *filename, uint32_t *num_images, uint32_t *rows, uint32_t *cols);
uint8_t* read_mnist_labels(const char *filename, uint32_t *num_labels);
void conv_forward(float *input, float *weights, float *bias, float *output, int in_channels, int out_channels, int kernel_size, int stride, int in_conv_w, int in_conv_h, int padding);
void max_pool_forward(float *input, float *output, int pool_size, int in_channels, int stride, int in_pool_w, int in_pool_h);
void fc_forward_one(float *input, float *weights_1, float *bias_1, float *output_1);
void fc_forward_two(float *input, float *weights_2, float *bias_2, float *output_2);
void relu_forward(float *input, int size);
void flatten_forward(float *input, float *output);
void readbmp(const char *filename, float *img);
void mnist_cnn(float *input, float *conv1_weights, float *conv1_bias, float *conv2_weights, float *conv2_bias, float *fc1_weights, float *fc1_bias, float *fc2_weights, float *fc2_bias, float *output);

// #define in_pool_channels 64
// #define in_fc1 3136
// #define out_fc1 128
// #define out_fc2 10
// #define in_flatten_channels 64
// #define in_flatten_w 7
// #define in_flatten_h 7
// #define IMG_W 28

// #define conv1_weights_size 32 * 1 * 3 * 3
// #define conv1_bias_len 32
// #define conv2_weights_size 64 * 32 * 3 * 3
// #define conv2_bias_len 64

#define in_pool_channels 32
#define in_fc1 1568
#define out_fc1 64
#define out_fc2 10
#define in_flatten_channels 32
#define in_flatten_w 7
#define in_flatten_h 7
#define IMG_W 28

#define conv1_weights_size 16 * 1 * 3 * 3
#define conv1_bias_len 16
#define conv2_weights_size 32 * 16 * 3 * 3
#define conv2_bias_len 32

// #define in_pool_channels 32
// #define in_fc1 1152
// #define out_fc1 64
// #define out_fc2 10
// #define in_flatten_channels 32
// #define in_flatten_w 6
// #define in_flatten_h 6
// #define IMG_W 28

// #define conv1_weights_size 16 * 1 * 3 * 3
// #define conv1_bias_len 16
// #define conv2_weights_size 32 * 16 * 3 * 3
// #define conv2_bias_len 32

int main(int argc, char **argv) {
    assert(sizeof(float) == 4);
    FILE *fp = fopen("./ExportPara/parameters_cnn.bin", "rb");
    if (!fp) {
        printf("无法打开参数文件！\n");
        return 1;
    }
    float *conv1_weights = (float*)malloc(sizeof(float) * conv1_weights_size);
    float *conv1_bias = (float*)malloc(sizeof(float) * conv1_bias_len);
    float *conv2_weights = (float*)malloc(sizeof(float) * conv2_weights_size);
    float *conv2_bias = (float*)malloc(sizeof(float) * conv2_bias_len);
    float *fc1_weights = (float*)malloc(sizeof(float) * out_fc1 * in_fc1);
    float *fc1_bias = (float*)malloc(sizeof(float) * out_fc1);
    float *fc2_weights = (float*)malloc(sizeof(float) * out_fc2 * out_fc1);
    float *fc2_bias = (float*)malloc(sizeof(float) * out_fc2);
    if (!conv1_weights || !conv1_bias || !conv2_weights || !conv2_bias || 
        !fc1_weights || !fc1_bias || !fc2_weights || !fc2_bias) {
        printf("内存分配失败！\n");
        fclose(fp);
        return 2;
    }
    size_t nread;
    nread = fread(conv1_weights, sizeof(float), conv1_weights_size, fp);
    if (nread != conv1_weights_size) {
        printf("读取卷积层1权重失败！\n");
        return 3;
    }
    nread = fread(conv1_bias, sizeof(float), conv1_bias_len, fp);
    if(nread != conv1_bias_len){
        printf("读取卷积层1偏置失败！\n");
        return 4;
    }
    nread = fread(conv2_weights, sizeof(float), conv2_weights_size, fp);
    if(nread != conv2_weights_size){
        printf("读取卷积层2权重失败！\n");
        return 5;
    }
    nread = fread(conv2_bias, sizeof(float), conv2_bias_len, fp);
    if(nread != conv2_bias_len){
        printf("读取卷积层2偏置失败！\n");
        return 6;
    }
    nread = fread(fc1_weights, sizeof(float), out_fc1 * in_fc1, fp);
    if(nread != out_fc1 * in_fc1){
        printf("读取全连接层1权重失败！\n");
        return 7;
    }
    nread = fread(fc1_bias, sizeof(float), out_fc1, fp);
    if(nread != out_fc1){        
        printf("读取全连接层1偏置失败！\n");
        return 8;
    }
    nread = fread(fc2_weights, sizeof(float), out_fc2 * out_fc1, fp);
    if(nread != out_fc2 * out_fc1){
        printf("读取全连接层2权重失败！\n");
        return 9;
    }
    nread = fread(fc2_bias, sizeof(float), out_fc2, fp);
    if(nread != out_fc2){
        printf("读取全连接层2偏置失败！\n");
        return 10;
    }
    fclose(fp);
    if (argc == 2) { 
        float img[IMG_W * IMG_W];
        float output_result[10];
        readbmp(argv[1], img);
        mnist_cnn(img, conv1_weights, conv1_bias, conv2_weights, conv2_bias, 
                 fc1_weights, fc1_bias, fc2_weights, fc2_bias, output_result);
        
        int number = 0;
        for (int i = 1; i < 10; i++) {
            if (output_result[i] > output_result[number]) {
                number = i;
            }
        }
        printf("The number is：%d\n", number);
    } else { 
        const char *image_file = "./ExportPara/data/t10k-images-idx3-ubyte";
        const char *label_file = "./ExportPara/data/t10k-labels-idx1-ubyte";
        uint32_t num_images, rows, cols, num_labels;
        uint8_t **images = read_mnist_images(image_file, &num_images, &rows, &cols);
        uint8_t *labels = read_mnist_labels(label_file, &num_labels);

        int correct = 0;
        for (int idx = 0; idx < num_images; idx++) { 
            float img[IMG_W * IMG_W];
            float output_result[10];
            for (int j = 0; j < IMG_W * IMG_W; j++) {
                img[j] = images[idx][j] / 255.0f;
            }
            mnist_cnn(img, conv1_weights, conv1_bias, conv2_weights, conv2_bias,
                     fc1_weights, fc1_bias, fc2_weights, fc2_bias, output_result);
            
            int number = 0;
            for (int j = 1; j < 10; j++) { 
                if (output_result[j] > output_result[number]) {
                    number = j;
                }
            }
            if (number == labels[idx]) {
                correct++;
            }
        }
        printf("The correction is %f\n", correct * 1.0 / num_images);
        for (uint32_t i = 0; i < num_images; i++) free(images[i]);
        free(images);
        free(labels);
    }
    free(conv1_weights);
    free(conv1_bias);
    free(conv2_weights);
    free(conv2_bias);
    free(fc1_weights);
    free(fc1_bias);
    free(fc2_weights);
    free(fc2_bias);
    return 0;
}

void conv_forward(float *input, float *weights, float *bias, float *output, 
                 int in_channels, int out_channels, int kernel_size, int stride, 
                 int in_conv_w, int in_conv_h, int padding)
{
    int out_w = (in_conv_w + 2 * padding - kernel_size) / stride + 1;
    int out_h = (in_conv_h + 2 * padding - kernel_size) / stride + 1;
    int padded_in_w = in_conv_w + 2 * padding;
    int padded_in_h = in_conv_h + 2 * padding;
    
    float *padded_input = malloc(in_channels * padded_in_w * padded_in_h * sizeof(float));
    memset(padded_input, 0, in_channels * padded_in_w * padded_in_h * sizeof(float));
    
    for(int i = 0; i < in_channels; i++){
        for(int j = 0; j < in_conv_h; j++){
            memcpy(&padded_input[i*padded_in_w*padded_in_h + (j+padding)*padded_in_w + padding],
                   &input[i*in_conv_w*in_conv_h + j*in_conv_w],
                   in_conv_w * sizeof(float));
        }
    }

    for(int i = 0; i < out_channels; i++){
        for(int j = 0; j < out_h; j++){
            for(int k = 0; k < out_w; k++){
                float sum = 0.0f;
                for(int l = 0; l < in_channels; l++){
                    for(int kh = 0; kh < kernel_size; kh++){
                        for(int kw = 0; kw < kernel_size; kw++){
                            int xh = j*stride + kh;
                            int xw = k*stride + kw;
                            int input_idx = (l*padded_in_h + xh)*padded_in_w + xw;
                            int weight_idx = i*(in_channels*kernel_size*kernel_size) 
                                          + l*(kernel_size*kernel_size) 
                                          + kh*kernel_size + kw;
                            sum += padded_input[input_idx] * weights[weight_idx];
                        }
                    }
                }
                output[(i*out_h + j)*out_w + k] = sum + bias[i];
            }
        }
    }
    free(padded_input);
}

void max_pool_forward(float *input, float *output, int pool_size, int in_channels ,int stride, int in_pool_w, int in_pool_h)
{
    int pool_w = (in_pool_w - pool_size) / stride + 1;
    int pool_h = (in_pool_h - pool_size) / stride + 1;
    for(int i = 0; i < in_channels; i++){
        for(int j = 0; j < pool_h; j++){
            for(int k = 0; k < pool_w; k++){
                float max_value = -1e10;
                for(int l = 0; l < pool_size; l++){
                    for(int m = 0; m < pool_size; m++){
                        int xh = j * stride + l;
                        int xw = k * stride + m;
                        float value =  input[i * in_pool_w * in_pool_h + xh * in_pool_w + xw];
                        if (value > max_value) max_value = value;
                    }
                }
                output[i * pool_w * pool_h + j * pool_w + k] = max_value;
            }
        }
    }
}

void fc_forward_one(float *input, float *weights_1, float *bias_1, float *output) {
    for (int i = 0; i < out_fc1; i++) {
        float sum = 0.0f;
        for (int j = 0; j < in_fc1; j++) {
            sum += input[j] * weights_1[i * in_fc1 + j]; 
        }
        output[i] = sum + bias_1[i];
    }
}

void fc_forward_two(float *input, float *weights_2, float *bias_2, float *output) {
    for (int i = 0; i < out_fc2; i++) {
        float sum = 0.0f;
        for (int j = 0; j < out_fc1; j++) {
            sum += input[j] * weights_2[i * out_fc1 + j]; 
        }
        output[i] = sum + bias_2[i];
    }
}


void relu_forward(float *input, int size)
{
    for(int i = 0; i < size; i++){
        if(input[i] < 0){
            input[i] = 0;
        }
    }
}

void flatten_forward(float *input, float *output)
{
    const int total_size = in_flatten_channels * in_flatten_w * in_flatten_h;
    memcpy(output, input, total_size * sizeof(float));
}

void readbmp(const char *filename, float *img)
{
    FILE *f = fopen(filename, "rb");
    if (!f) {
        printf("Can not open file %s\n", filename);
        exit(1);
    }


    uint8_t file_header[14];
    size_t readsize = fread(file_header, 1, 14, f);
    if (readsize != 14) {
        printf("Failed to read file header\n");
        fclose(f);
        exit(1);
    }
    
    uint8_t info_header[40];
    readsize = fread(info_header, 1, 40, f);
    if (readsize != 40) {
        printf("Failed to read info header\n");
        fclose(f);
        exit(1);
    }

    int width = *(int*)&info_header[4];
    int height = *(int*)&info_header[8];
    uint16_t bit_count = *(uint16_t*)&info_header[14];
    if (bit_count != 24) {
        printf("Only 24-bit bmp is supported\n");
        fclose(f);
    }
    uint32_t pixel_offset = *(uint32_t*)&file_header[10];
    fseek(f, pixel_offset, SEEK_SET);
    int row_bytes = ((width * 3 + 3) / 4) * 4;
    uint8_t *row_buf = malloc(row_bytes);
    for (int y = height - 1; y >= 0; --y){
        readsize = fread(row_buf, 1, row_bytes, f);
        if (readsize != row_bytes) {
            printf("Failed to read row %d\n", y);
            fclose(f);
            exit(1);
        }
        for (int x = 0; x < width; ++x){
            uint8_t B = row_buf[x * 3 + 0];
            uint8_t G = row_buf[x * 3 + 1];
            uint8_t R = row_buf[x * 3 + 2];
            float gray = (float)(0.299f * R + 0.587f * G + 0.114f * B) / 255.0f;
            img[y * width + x] = gray;
        }
    }
    free(row_buf);
    fclose(f);
}

uint32_t read_big_endian(FILE *fp)
{
    uint8_t bytes[4];
    size_t readsize = fread(bytes, sizeof(uint8_t), 4, fp);
    if (readsize != 4) {
        printf("Failed to read big-endian integer\n");
        exit(1);
    }
    
    return (bytes[0] << 24) | (bytes[1] << 16) | (bytes[2] << 8) | bytes[3];
}

uint8_t** read_mnist_images(const char *filename, uint32_t *num_images, uint32_t *rows, uint32_t *cols)
{
    FILE *fp = fopen(filename, "rb");
    if(!fp){
        perror("Falied to open image file");
        exit(1);
    }
    uint32_t magic = read_big_endian(fp);
    if(magic != 0x00000803){
        fprintf(stderr, "Invalid image file magic number: %08X\n", magic);
        exit(1);
    }
    *num_images = read_big_endian(fp);
    *rows = read_big_endian(fp);
    *cols = read_big_endian(fp);

    uint8_t **images = malloc(*num_images * sizeof(uint8_t*));
    for(uint32_t i = 0; i < *num_images; ++i){
        images[i] = malloc((*rows) * (*cols) * sizeof(uint8_t));
        size_t readsize = fread(images[i], sizeof(uint8_t), (*rows * *cols), fp);
        if(readsize != (*rows * *cols)){
            printf("Failed to read all images\n");
            exit(1);
        }

    }

    fclose(fp);
    return images;
}

uint8_t* read_mnist_labels(const char *filename, uint32_t *num_labels)
{
    FILE *fp = fopen(filename, "rb");
    if(!fp){
        perror("Failed to open label file");
        exit(1);
    }

    uint32_t magic = read_big_endian(fp);
    if(magic != 0x00000801){
        fprintf(stderr, "Invalid label file magic number: %08X\n", magic);
        exit(1);
    }

    *num_labels = read_big_endian(fp);

    uint8_t *labels = malloc(*num_labels * sizeof(uint8_t));
    size_t readsize = fread(labels, sizeof(uint8_t), *num_labels, fp);
    if(readsize != *num_labels){
        printf("Failed to read all labels\n");
        exit(1);
    }
    fclose(fp);
    return labels;
}

void mnist_cnn(float *input, float *conv1_weights, float *conv1_bias, 
               float *conv2_weights, float *conv2_bias, 
               float *fc1_weights, float *fc1_bias, 
               float *fc2_weights, float *fc2_bias, float *output) 
{
    float conv1_output[16 * 28 * 28];   
    float pool1_output[32 * 14 * 14];   
    float conv2_output[32 * 28 * 28];   
    float pool2_output[32 * 7 * 7];      
    float fatten_output[in_fc1];         
    float fc1_output[out_fc1];           
    conv_forward(input, conv1_weights, conv1_bias, conv1_output, 1, 16, 3, 1, 28, 28, 1);
    relu_forward(conv1_output, 16 * 28 * 28);
    conv_forward(conv1_output, conv2_weights, conv2_bias, conv2_output, 16, 32, 3, 1, 28, 28, 1);
    relu_forward(conv2_output, 32 * 28 * 28);
    max_pool_forward(conv2_output, pool1_output, 2, 32, 2, 28, 28);
    max_pool_forward(pool1_output, pool2_output, 2, 32, 2, 14, 14);
    flatten_forward(pool2_output, fatten_output);
    fc_forward_one(fatten_output, fc1_weights, fc1_bias, fc1_output);
    relu_forward(fc1_output, out_fc1);
    fc_forward_two(fc1_output, fc2_weights, fc2_bias, output);
}




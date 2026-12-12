A website for showcase our pipeline

The web should be written in NextJS with Python API (for model)
The models should be used from the Huggingface published version


It has 3 page, train and test, and demo

# Train
- the train should has a dropdown to choose between dataset (RAF-DB missing label version 100, 400, 2000, 4000)
- the train should contains a table that lists out all sample in train set
- the row with labeled field should be sorted on top
- the row should has a "explain" button, that shows up a popup
- the popup should explain thoroughly HOW the data is processed and put into the train steps by steps, with the image as example, and the model REAL
processing result (like how its label the image, what confidence), just use our
already-done model to demonstrate
- reference: PAPER/figures/method.png


# Test
- the test should list out the models (all model that we trained)
- the test UI should contains a table that list out test samples
- the samples should has its gold and the model predicted label
- each row should has a "explain", for detailed on model prediction (probability logits, ...) as a popup

# Demo
- the demo should has a dropdown to choose model from our trained model
- the demo should has a place to upload image
- the demo should contains "inference" button, then when click it, the model
will run and return result, and then show result like the "explain" feature on test set

# Update
My feedbacks on the web will be typed by me here as history

- Update lại các công thức toán để chúng render cho đún, ví dụ T_c, nên được render đúng thành T có chữ c nhỏ ở dưới chẳng hạn, hãy tìm thư viện render công thức toán kiểu MathTex
- Phần train cũng nên cho chọn mô hinh, để thêm mô hình ResNet-18 pretrained on Celeb nữa vì hiện tại mô hình toàn softmax confidence 100%
- Model trong các dropdown nên để đúng tên trên huggingface, và thêm option model supervised thiếu nhãn, và cả model ResNet-18 pretrained on Celeb dataset ban đầu nữa
- Thay vì chỉ hiện top 3 class ở UI test thì hãy hiện all class đi, vì số class không nhiều
- the demo should crop and process input image to fit ImageNet standard
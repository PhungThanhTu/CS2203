# Structure

1. Giới thiệu bài toán & Tổng quan đề tài
- Bài toán nhận diện cảm xúc khuôn mặt
- Vấn đề thiếu nhãn

2. Ngữ liệu
- EDA tập RAF DB
- Tiền xử lý (bỏ nhãn)

3. Độ đo đánh giá

4. Phương pháp đề xuất

5. Quy trình thực nghiệm
- Các siêu tham số (hyper parameter)
- Cấu hình phần cứng (hardware, OS)

6. Kết quả
- Bảng kết quả, so sánh với fine-tune, và với EMA (lấy từ paper, ko làm lại thực nghiệm)

7. Phân tích lỗi
- Phân tích những trường hợp mô hình trả về sai, những case như nào mô hình sẽ thường sai

8. Demo

9. Q&A

# Detailed

> Gợi ý dùng: 18 slide chính, ~1 phút/slide (15–20 phút), cộng 3–4 slide dự phòng cho Q&A.
> Mỗi slide gồm **Nội dung slide** (đưa lên slide) và **Lời thoại** (nói miệng).
> Số liệu lấy từ `outputs/refaug/`, `outputs/baseline/`, `outputs/aug/` và `PAPER/main.tex`.

---

## 1. Giới thiệu bài toán & Tổng quan đề tài

### Slide 1 — Nhận diện cảm xúc khuôn mặt (FER)

**Nội dung slide**
- Định nghĩa: cho một ảnh khuôn mặt, dự đoán một trong $K$ biểu cảm cơ bản.
- Hình minh hoạ 7 lớp:

![Bảy lớp RAF-DB](presentation/rafdb_7classes.png)

*Hình 1: Bảy lớp cảm xúc, mỗi lớp một ảnh (lấy từ tập có nhãn — sẽ giới thiệu ở phần Ngữ liệu).*

- Công thức tổng quát:
  - Dữ liệu: $\mathcal{D}=\{(x_i,y_i)\}_{i=1}^{N}$, với $x_i\in\mathbb{R}^{H\times W\times3}$ và $y_i\in\{1,\dots,K\}$.
  - Mô hình: $f_\theta:\mathcal{X}\to\Delta^{K-1}$, ánh xạ ảnh sang phân bố xác suất trên $K$ lớp.
  - Học tham số:

$$
\theta^*=\arg\min_\theta\;\frac{1}{N}\sum_{i=1}^{N}\mathcal{L}\big(f_\theta(x_i),\,y_i\big)
$$

  - Dự đoán: $\hat{y}=\arg\max_k f_\theta(x)_k$.
- Khó khăn: góc mặt, ánh sáng, che khuất, biểu cảm pha trộn, nhãn mang tính chủ quan.
- Ứng dụng: tương tác người–máy, y tế, giáo dục, an toàn lái xe.

**Lời thoại**
> "Nhận diện cảm xúc khuôn mặt là bài toán: cho một ảnh mặt, dự đoán xem người đó đang biểu cảm gì trong một tập lớp hữu hạn. Về mặt toán học, ta có N cặp ảnh–nhãn, mô hình f_θ nhận ảnh và trả về phân bố xác suất trên K lớp; học là tối thiểu hoá loss trung bình trên tập đó, và dự đoán là chọn lớp có xác suất cao nhất. Khó ở chỗ cùng một cảm xúc nhưng góc mặt, ánh sáng, che khuất và mức độ biểu cảm rất khác nhau; thêm nữa, nhãn cảm xúc mang tính chủ quan, hai người gán nhãn có thể bất đồng."

### Slide 2 — Vấn đề thiếu nhãn

**Nội dung slide**
- Định nghĩa (độc lập với dataset cụ thể): chia $\mathcal{D}=\mathcal{S}\cup\mathcal{U}$ với
  $|\mathcal{S}|=M$, $|\mathcal{U}|=N-M$, và $M\ll N$.
  - $\mathcal{S}$: ảnh **có nhãn**.
  - $\mathcal{U}$: ảnh **chưa có nhãn**.
- Ba chế độ:

| Chế độ | Nhãn dùng được | Bài toán |
|---|---|---|
| Đủ nhãn (fully supervised) | $M=N$ | supervised |
| **Thiếu nhãn** (semi-supervised) | $0<M\ll N$ | **đề tài này** |
| Không nhãn (unsupervised) | $M=0$ | clustering / self-supervised |

- Phân biệt:
  - **Không nhãn**: không có nhãn nào → phải tự tạo tín hiệu (clustering, tiền huấn luyện tự giám sát).
  - **Thiếu nhãn**: có một ít nhãn, phần lớn không → dùng cả hai nguồn.
  - **Đủ nhãn**: mọi ảnh đều có nhãn → học có giám sát thuần.
- Mục tiêu:

$$
\theta^*=\arg\min_\theta\;
\underbrace{\frac{1}{M}\sum_{(x,y)\in\mathcal{S}}\mathcal{L}_{\mathrm{sup}}\big(f_\theta(x),y\big)}_{\text{tín hiệu có nhãn}}
+\;\lambda\underbrace{\mathcal{R}\big(\mathcal{U};\theta\big)}_{\text{tín hiệu từ ảnh chưa nhãn}}
$$

- Vì sao bài toán này thực tế: nhãn đắt (chủ quan, phải bỏ phiếu nhiều lần), ảnh chưa nhãn rẻ và nhiều.
- Hướng đi của đề tài: tái hiện một phương pháp semi-supervised FER, so sánh với fine-tune trên cùng số nhãn, và thử một augmentation mới.
- Đề tài chọn bốn mức $M\in\{100,400,2000,4000\}$ (dataset cụ thể ở phần sau).

**Lời thoại**
> "Vấn đề thiếu nhãn phát biểu độc lập với dataset: ta có một tập ảnh, chia thành S có nhãn và U chưa nhãn, với số ảnh có nhãn M rất nhỏ so với tổng N. Cần phân biệt ba chế độ: đủ nhãn là M bằng N, học có giám sát thuần; không nhãn là M bằng 0, phải dùng clustering hoặc tự giám sát; còn thiếu nhãn là ở giữa — có một ít nhãn để neo, phần lớn ảnh chưa nhãn để học thêm. Mục tiêu gồm hai phần: loss có nhãn trên S, cộng một số hạng regularization rút ra từ U. Hướng đi của đề tài là tái hiện một phương pháp semi-supervised, so sánh với fine-tune, và thử thêm một augmentation; em chọn bốn mức M là 100, 400, 2000 và 4000. Dataset cụ thể em sẽ giới thiệu ngay sau đây."

---

## 2. Ngữ liệu

### Slide 3 — EDA tập RAF-DB

**Nội dung slide**
- Bảng phân bố lớp:

| Lớp | Số ảnh train | Tỷ lệ |
|---|---:|---:|
| Surprise | 1.290 | 10,5% |
| Fear | 281 | 2,3% |
| Disgust | 717 | 5,8% |
| Happiness | 4.772 | 38,9% |
| Sadness | 1.982 | 16,2% |
| Anger | 705 | 5,7% |
| Neutral | 2.524 | 20,6% |

- Nhận xét: lệch lớp mạnh (Happiness gấp **17 lần** Fear).
- Ảnh đã align, kích thước gốc 100×100.
- Vài ảnh mẫu mỗi lớp, chú thích lớp khó: Fear/Disgust/Neutral.

**Lời thoại**
> "RAF-DB có 12.271 ảnh train và 3.068 ảnh test, chia 7 lớp. Điều đáng chú ý là mất cân bằng rất mạnh: Happiness có 4.772 ảnh, gấp 17 lần Fear với 281 ảnh. Ảnh đã được align sẵn nên không cần chạy MTCNN. Chính sự lệch lớp này là lý do phương pháp phải dùng ngưỡng riêng cho từng cảm xúc, thay vì một ngưỡng chung."

### Slide 4 — Tiền xử lý & chia nhãn

**Nội dung slide**
- Pipeline ảnh: 100×100 → Resize 224 → Normalize ImageNet.
- **Bỏ nhãn**: chỉ giữ $M$ ảnh có nhãn; phần còn lại vào $\mathcal{U}$.
- Chia theo lớp (theo README của paper):

| M | Fear | Mỗi lớp còn lại |
|---:|---:|---:|
| 100 | 10 | 15 |
| 400 | 40 | 60 |
| 2000 | 200 | 300 |
| 4000 | 250 | 625 |

- Ghi chú: hàm `data_split()` trong code gốc **bị lỗi** — ở M=100 nó gán nhãn gần như cả tập train. Em dựng lại theo bảng README.

**Lời thoại**
> "Em giữ đúng cách chia của paper: Fear nhận M/10 nhãn, nhưng tối đa 250; sáu lớp còn lại chia đều phần còn lại. Đây là điểm em phải sửa so với code gốc, vì hàm chia nhãn trong repo bị lỗi: ở mức 100 nhãn, phép chia ra số âm và hàm gán nhãn gần như toàn bộ tập train. Nếu dùng nguyên code thì thí nghiệm 100 nhãn không còn là 100 nhãn nữa."

---

## 3. Độ đo đánh giá

### Slide 5 — Bốn độ đo và lý do chọn

**Nội dung slide**
- **Accuracy**: con số chính, dễ so với paper.
- **Macro-F1**: trung bình F1 trên 7 lớp, không bị lớp đông lấn át.
- **Per-class recall**: biết lớp nào yếu.
- **ECE** (Expected Calibration Error): đo mức lệch giữa confidence và độ chính xác thật.
- Công thức ngắn:

$$
F_1^{\text{macro}}=\frac17\sum_{c=1}^{7}\frac{2P_cR_c}{P_c+R_c},
\qquad
\mathrm{ECE}=\sum_{m=1}^{10}\frac{|B_m|}{n}\left|\mathrm{acc}(B_m)-\mathrm{conf}(B_m)\right|
$$

- Nhấn mạnh: **test chỉ được đánh giá một lần**, không chọn epoch.

**Lời thoại**
> "Vì dữ liệu lệch lớp, accuracy một mình không đủ; em báo thêm macro-F1 và recall từng lớp. Ngoài ra phương pháp dựa trên confidence, nên em đo cả ECE: nếu mô hình nói 'chắc 95%' mà chỉ đúng 60% thì ngưỡng dựa trên confidence sẽ không đáng tin. Một điểm quan trọng về protocol: em đánh giá test đúng một lần sau khi train xong, không chọn epoch tốt nhất trên test như bản gốc."

---

## 4. Phương pháp đề xuất

### Slide 6 — Tổng quan Ada-CM

**Nội dung slide**
- Hình:

![Sơ đồ một vòng lặp Ada-CM](PAPER/figures/method.png)

*Hình 2: Một vòng lặp huấn luyện Ada-CM — nhánh chưa nhãn ở trên, EMA teacher ở dưới.*
- Bốn thành phần:
  1. Nhánh có nhãn: CE.
  2. Nhãn giả từ hai view yếu.
  3. Ngưỡng thích nghi theo lớp.
  4. Mẫu bị loại → contrastive.
- Một câu: *"Self-training + ngưỡng per-class + lưới contrastive"*.
- Ghi chú: EMA teacher **không** tạo nhãn.

**Lời thoại**
> "Ada-CM là self-training. Mô hình tự đoán nhãn cho ảnh chưa nhãn, nhưng chỉ tin khi độ tin cậy vượt một ngưỡng. Điểm đóng góp của paper là ngưỡng đó được tính riêng cho từng cảm xúc. Ngoài ra, ảnh không đủ tin không bị vứt đi mà vẫn được học bằng contrastive. Em sẽ đi qua từng phần."

### Slide 7 — Nhãn giả từ hai view yếu

**Nội dung slide**
- Weak view: Resize 224 → crop lệch (p=0.5) → lật ngang.
- Hai view độc lập $x^{w_1}, x^{w_2}$ → trung bình softmax:

$$
\bar p=\tfrac12\left(\mathrm{softmax}\,f(x^{w_1})+\mathrm{softmax}\,f(x^{w_2})\right),
\quad
\hat y=\arg\max_c \bar p_c,
\quad
c=\bar p_{\hat y}
$$

- Ví dụ thật (ảnh `train_08180`):
  - View 1: Neutral 94,6% / Happiness 5,4%
  - View 2: Neutral 7,4% / Happiness 92,5%
  - Trung bình: Neutral 51,0% / Happiness 48,9% → nhãn giả Neutral, $c=0.51$.
- Vì sao hai view: giảm may rủi của một phép crop.

**Lời thoại**
> "Với mỗi ảnh chưa nhãn, em tạo hai phiên bản biến đổi nhẹ, cho qua mô hình, lấy trung bình xác suất rồi chọn lớp cao nhất. Ví dụ thật này cho thấy vì sao cần hai view: một view nghiêng hẳn về Neutral, view kia nghiêng hẳn về Happiness; trung bình lại gần như hòa. Nếu chỉ dùng một view thì nhãn giả phụ thuộc vào may rủi của phép cắt ảnh."

### Slide 8 — Ngưỡng thích nghi theo lớp (đóng góp chính)

**Nội dung slide**
- Ý tưởng: mỗi cảm xúc một ngưỡng, tính từ confidence trên ảnh **có nhãn đoán đúng**.
- Công thức:

$$
T_c=\max\left(\frac{0.97\,\overline{\mathrm{conf}}_c}{1+e^{-\epsilon}},\;0.8\right)
$$

- Đọc bằng lời: 0,97 × confidence trung bình; chia cho $1+e^{-\epsilon}$ để **siết dần**; sàn 0,8.
- Ví dụ: Happiness, epoch 12, conf ≈ 1,0000 → $T=0.9700$ (đúng log).
- Vì sao không dùng một ngưỡng chung: các lớp lệch nhau rất nhiều, một ngưỡng
  chung sẽ nuốt nhầm lớp khó hoặc bỏ phí lớp dễ.

**Lời thoại**
> "Đây là phần chính. Với FER, một ngưỡng chung là sai vì lớp rất lệch: Happiness dễ, Fear khó. Nên mỗi lớp có ngưỡng riêng, tính từ độ tin cậy của các ảnh có nhãn mà mô hình đã đoán đúng. Công thức có ba phần: hệ số 0,97, hệ số siết dần theo epoch, và sàn 0,8. Điểm quan trọng là thống kê lấy từ **nhãn đúng** trên tập có nhãn, nên nó không bị chính dự đoán của mô hình trên tập chưa nhãn làm nhiễu."

### Slide 9 — Mẫu bị loại, loss tổng, EMA

**Nội dung slide**
- Mẫu bị loại: không có nhãn, nhưng hai view là cùng ảnh → kéo feature lại gần nhau (contrastive).
- Loss tổng:

$$
\mathcal{L}=0.5\,\mathcal{L}_{\mathrm{ce}}+\mathcal{L}_{\mathrm{u}}+0.1\,\mathcal{L}_{\mathrm{con}}
$$

- Bảng nhanh:

| Loss | Trên ảnh | Đích | View |
|---|---|---|---|
| $\mathcal{L}_{\mathrm{ce}}$ | có nhãn | nhãn người | yếu |
| $\mathcal{L}_{\mathrm{u}}$ | được nhận | nhãn giả | mạnh |
| $\mathcal{L}_{\mathrm{con}}$ | bị loại | không nhãn | hai yếu |

- EMA teacher: $\theta' \leftarrow 0.999\theta' + 0.001\theta$; chỉ dùng để tính ngưỡng và đánh giá.
- Teacher **không cho đáp án**: nó chỉ cấp một con số ngưỡng cho mỗi lớp.

**Lời thoại**
> "Ảnh bị loại vẫn được học, nhưng không bằng nhãn: em kéo hai feature của cùng một ảnh lại gần nhau. Loss tổng gồm ba phần với trọng số 0,5 – 1 – 0,1. Cuối cùng là EMA teacher: một bản sao chậm của mô hình, cập nhật 99,9% bản thân và 0,1% student. Nó chỉ dùng để tính ngưỡng và đánh giá, không bao giờ đưa ra đáp án cho student."

---

## 5. Quy trình thực nghiệm

### Slide 10 — Siêu tham số

**Nội dung slide**

| Thành phần | Giá trị |
|---|---|
| Backbone | ResNet-18 pretrain MS-Celeb-1M |
| Input | 224×224 |
| Batch | 16 có nhãn + 16 chưa nhãn |
| Optimizer | Adam, lr $5\times10^{-4}$ |
| Schedule | 20 epoch × 800 iteration |
| EMA decay | 0,999 |
| Contrastive temperature | 0,07 |
| Loss weights | 0,5 / 1,0 / 0,1 |
| Seed | 5 |
| Augmentation | weak + RandAugment(3,5) + Cutout (bản gốc) |

**Lời thoại**
> "Toàn bộ siêu tham số lấy đúng theo code gốc: ResNet-18 pretrain MS-Celeb, 224, batch 16, Adam 5e-4, 20 epoch mỗi epoch 800 vòng, EMA 0,999, seed 5. Một chi tiết em phát hiện: RandAugment trong code gốc bỏ qua tham số magnitude và luôn áp Cutout, nên em port đúng hành vi đó thay vì dùng bản torchvision."

### Slide 11 — Phần cứng, phần mềm, protocol

**Nội dung slide**
- GPU: RTX 3070 Ti Laptop, 8 GB.
- OS: Windows 11; Python + PyTorch, môi trường conda `cv`.
- Thời gian: 64–86 phút / lần chạy.
- Protocol:
  - Train mù với test.
  - Test đánh giá **một lần**, từ EMA weights cuối.
  - Không chọn epoch, không TTA.
- Pipeline 4 file: `train.py`, `evaluation.py`, `inference.py`, `utils.py`.

**Lời thoại**
> "Em chạy trên một GPU laptop 8 GB, mỗi lần khoảng 77 phút. Điểm em muốn nhấn là protocol: bản gốc đánh giá test sau mỗi epoch và giữ epoch tốt nhất, tức là dùng nhãn test để chọn. Em không làm vậy; em train xong rồi đánh giá đúng một lần. Vì thế số của em không so trực tiếp được với số công bố, và em ghi rõ điều đó."

---

## 6. Kết quả

### Slide 12 — Bảng kết quả chính

**Nội dung slide**

| Nhãn | Fine-tune | Ada-CM (em) | Paper | Chênh |
|---:|---:|---:|---:|---:|
| 100 | 50,09 | **64,06 ± 2,20** | 62,36 ± 1,10 | **+1,70** |
| 400 | 69,49 | 73,39 ± 0,81 | 74,44 ± 1,53 | −1,05 |
| 2000 | 79,50 | 80,66 ± 0,27 | 82,05 ± 0,22 | −1,39 |
| 4000 | 82,15 | 82,92 ± 0,15 | 84,42 ± 0,49 | −1,50 |

- Ghi chú: Paper = best epoch, 5 seed, EMA teacher; em = **mean ± std trên 3 seed (5, 6, 7)**, mỗi seed đánh giá một lần.
- Ở 100 nhãn, kết quả **vượt** con số công bố (+1,70) dù protocol khắt khe hơn.

**Lời thoại**
> "Đây là bảng chính, số của em là trung bình trên 3 seed. Cột fine-tune là cùng backbone, cùng lịch train, chỉ dùng M ảnh có nhãn. Ở 100 nhãn, Ada-CM hơn fine-tune 14,0 điểm; ở 400 hơn 3,9; ở 2000 hơn 1,2; đến 4000 còn 0,8. So với paper, em cao hơn ở 100 nhãn, còn 400–4000 thấp hơn 1,0–1,5 điểm. Phần chênh lệch chủ yếu do protocol đánh giá: paper chọn epoch tốt nhất trên test, em đánh giá đúng một lần."

### Slide 13 — So sánh với fine-tune

**Nội dung slide**
- Biểu đồ cột: Fine-tune vs Ada-CM theo 4 mức nhãn.
- Bảng lợi thế: **+13,97 / +3,90 / +1,16 / +0,77**.
- Thông điệp: dữ liệu chưa nhãn đáng giá nhất khi nhãn khan hiếm.
- Trả lời "có phải chỉ nhờ pretraining?": ở 100 nhãn, 50,1/64,1 điểm đến từ feature + nhãn; **14,0 điểm** đến từ 11.871 ảnh chưa nhãn.

**Lời thoại**
> "Đây là câu trả lời cho câu hỏi quan trọng nhất: nếu chỉ fine-tune trên 100 ảnh thì được 50,1%; thêm 11.871 ảnh chưa nhãn thì lên 64,1%. Vậy 14,0 điểm là nhờ dữ liệu chưa nhãn, không phải chỉ nhờ pretrain. Nhưng khi có 4000 nhãn, lợi thế chỉ còn 0,8 điểm — đúng bản chất của semi-supervised: chỉ đáng khi thiếu nhãn."

### Slide 14 — Thí nghiệm mới: Gaussian blur

**Nội dung slide**

| Nhãn | Reference | + Blur | Δ |
|---:|---:|---:|---:|
| 100 | 64,06 ± 2,20 | **65,36 ± 0,47** | **+1,30** |
| 400 | 73,39 ± 0,81 | 73,89 ± 0,53 | +0,50 |
| 2000 | 80,66 ± 0,27 | 80,40 ± 0,12 | −0,26 |
| 4000 | 82,92 ± 0,15 | 82,70 ± 0,56 | −0,22 |

- Blur đặt **chỉ** trên view mạnh của ảnh chưa nhãn: `GaussianBlur(k=5, σ∈[0,1], p=0.5)`.
- Không chạm nhãn có nhãn, không chạm hai view yếu, không chạm ngưỡng.
- Ở 100 nhãn: +1,30 điểm, và **std giảm từ 2,20 xuống 0,47**.
- Ở 400: +0,50 điểm; mô hình đã tự học được phần lớn bất biến đó.
- Từ **2000 nhãn**: không còn tác dụng (−0,26 và −0,22, trong nhiễu).
- Hiệu ứng **nhỏ nhưng nhất quán** ở hai mức ít nhãn; con số +6,55 của một seed trước đó không lặp lại khi chạy 3 seed.

**Lời thoại**
> "Đây là thí nghiệm khác với paper. Em thêm Gaussian blur vào view mạnh của ảnh chưa nhãn, giữ nguyên mọi thứ khác. Chạy 3 seed, ở 100 nhãn blur tăng 1,3 điểm, không lớn, nhưng độ lệch giữa seed giảm từ 2,2 xuống 0,47. Ở 400 nhãn tăng 0,5 điểm. Từ 2000 nhãn trở lên thì không còn tác dụng: −0,26 và −0,22, nằm trong nhiễu. Đây là cải thiện nhẹ ở chế độ ít nhãn, không phải bước nhảy; con số +6,55 của một seed trước đó không lặp lại, nên em báo cáo trung bình 3 seed."

---

## 7. Phân tích lỗi

### Slide 15 — Recall từng lớp & calibration

**Nội dung slide**
- Bảng recall ở 100 và 4000 nhãn:

| Lớp | 100 | 4000 |
|---|---:|---:|
| Surprise | 58,9 | 87,6 |
| Fear | 45,0 | 60,4 |
| Disgust | 31,5 | 78,1 |
| Happiness | 82,9 | 88,6 |
| Sadness | 54,3 | 82,8 |
| Anger | 66,0 | 84,0 |
| Neutral | 50,0 | 74,2 |

- Happiness dễ nhất; Fear/Disgust khó nhất ở 100 nhãn.
- Fear **không tăng đơn điệu**: 67,6 ở 2000 → 60,4 ở 4000.
- ECE: 0,281 → 0,116; model 100 nhãn tự tin 0,96 nhưng chỉ đúng 64%.

**Lời thoại**
> "Nhìn theo lớp: Happiness luôn dễ nhất, Fear và Disgust khó nhất khi chỉ có 100 nhãn. Điều đáng chú ý là Fear không tăng đơn điệu: 67,6 ở 2000 nhưng 60,4 ở 4000. Với 3 seed, em đọc đó là dao động, nhưng nó khớp với cơ chế: Fear có ít nhãn nhất nên ước lượng ngưỡng nhiễu nhất. Calibration cũng đáng nói: ở 100 nhãn mô hình tự tin 0,96 nhưng chỉ đúng 64%, ECE 0,281; đến 4000 ECE giảm còn 0,116."

### Slide 16 — Những case mô hình thường sai

**Nội dung slide**
- Confusion matrix (4000 nhãn):

![Confusion matrix](PAPER/figures/confusion.png)

*Hình 3: Confusion matrix trên tập test, mô hình 4000 nhãn. Lỗi tập trung ở **Fear ↔ Sadness ↔ Neutral**.*
- Ba kiểu sai điển hình:
  1. **Fear → Sadness/Neutral**: biểu cảm mờ, không có tín hiệu mạnh ở mắt/miệng.
  2. **Neutral → Sadness**: khuôn mặt trung tính bị đọc thành buồn.
  3. **Disgust → Anger/Fear**: nhíu mày/mũi dễ lẫn.
- Case cơ chế (ảnh `train_08180`, nhãn thật Happiness):
  - View 1: Neutral 94,6%; View 2: Happiness 92,5%
  - Trung bình: Neutral 51,0% → nhãn giả **sai**
  - $c=0.51 < T=0.97$ → bị loại → chỉ học contrastive.
- Kết luận: ngưỡng hoạt động đúng — nó chặn nhãn sai thay vì học vào.

**Lời thoại**
> "Lỗi tập trung ở ba lớp Fear, Sadness, Neutral vì chúng có biểu cảm gần nhau. Case đáng chú ý là ảnh này: hai view bất đồng hoàn toàn, một view nói Neutral 95%, view kia nói Happiness 92%. Trung bình ra Neutral 51%, là nhãn sai. Nhưng vì độ tin cậy 0,51 thấp hơn ngưỡng 0,97, mẫu bị loại và chỉ đóng góp vào contrastive. Đây là ví dụ cho thấy ngưỡng per-class làm đúng việc của nó: không học nhãn sai."

---

## 8. Demo

### Slide 17 — Demo

**Nội dung slide**
- Web demo: 3 trang **Train / Test / Demo** (Next.js + FastAPI).
- Train: bảng toàn bộ ảnh train, ảnh có nhãn xếp trên; nút *Explain* → từng bước xử lý với kết quả thật của model (2 weak view, nhãn giả, ngưỡng $T_c$, loss).
- Test: bảng 3.068 ảnh test, cột gold cạnh cột dự đoán; *Explain* → phân bố 7 lớp + ngưỡng.
- Demo: chọn model, tải ảnh lên, bấm *Inference* → kết quả như trang Test.
- Checkpoint công khai trên Hugging Face: 8 repo (`rafdb-fer-adacm-{100,400,2000,4000}` và `rafdb-fer-supervised-{100,400,2000,4000}`) → **không cần source code huấn luyện**.
- Web có 9 model để chọn: 4 Ada-CM, 4 supervised, và ResNet-18 MS-Celeb (frozen) làm mốc so sánh — model frozen cho confidence thấp (0,2–0,5) nên thấy rõ tác dụng của việc fine-tune.
- Kịch bản demo:
  1. Ảnh Happiness rõ ràng → đúng, confidence cao.
  2. Ảnh Fear mờ → dự đoán Sadness/Neutral, confidence thấp.
  3. Ảnh Neutral → dễ bị kéo sang Sadness.
- Nếu không demo trực tiếp: video 30 giây hoặc ảnh chụp màn hình.

**Lời thoại**
> "Phần demo là một web nhỏ gồm ba trang. Trang Train cho xem toàn bộ dữ liệu huấn luyện và bấm Explain để thấy đúng quy trình: hai view yếu, nhãn giả, ngưỡng từng lớp, rồi loss tương ứng. Trang Test so nhãn vàng với nhãn mô hình đoán. Trang Demo thì em tải một ảnh lên và bấm Inference. Bốn checkpoint đã public trên Hugging Face nên người khác tải về chạy được mà không cần code huấn luyện. Em sẽ thử ba ảnh: Happiness rõ, Fear mờ, và Neutral. Mục đích không phải khoe mô hình đúng hết, mà cho thấy nó sai ở đâu và confidence thấp tương ứng."

---

## 9. Q&A

### Slide 18 — Cảm ơn & Q&A

**Nội dung slide**
- Tiêu đề: *Thank you — Questions?*
- Ba dòng tóm tắt:
  - Missing-label FER trên RAF-DB.
  - Ada-CM: ngưỡng per-class + contrastive cho mẫu bị loại.
  - Kết quả: +14,0 điểm so với fine-tune ở 100 nhãn; blur +1,30.
- Mã nguồn: `PIPELINE/` (4 file), paper: `PAPER/main.pdf`.

**Lời thoại**
> "Em xin cảm ơn. Tóm lại: em tái hiện Ada-CM, so sánh với fine-tune, và thêm một thí nghiệm blur. Kết quả cho thấy dữ liệu chưa nhãn đáng giá nhất khi nhãn khan hiếm. Em sẵn sàng nhận câu hỏi."

---

## Slide dự phòng — Câu hỏi thường gặp

### Q1. Teacher có phải là mạng thứ hai không?
**Trả lời**: Không. Nó là bản sao trọng số của chính student, cập nhật chậm ($\theta' \leftarrow 0.999\theta' + 0.001\theta$), không thêm tham số và không nhận gradient. Nó chỉ cấp một con số ngưỡng cho mỗi lớp và cung cấp bộ trọng số dùng cho lần đánh giá cuối.

### Q2. Vì sao không dùng teacher mạnh bên ngoài (CLIP, AffectNet)?
**Trả lời**: Đã cân nhắc. Teacher ngoài domain tốt nhất chỉ khoảng 60–66% trên RAF-DB, thấp hơn hoặc tương đương student 100 nhãn (64,1%) và chắc chắn thấp hơn student 400 nhãn (73,4%). Một teacher yếu sẽ kéo student xuống. Teacher nội bộ (4000 nhãn, 82,9%) thì đã dùng nhãn — là upper bound, không phải zero-shot.

### Q3. Vì sao số của em thấp hơn paper ở 100–400 nhãn?
**Trả lời**: Hai lý do: (1) paper chọn epoch tốt nhất trên test, em đánh giá một lần; (2) paper 5 seed, em 3 seed. Ở 100 nhãn em cao hơn số công bố (+1,70); ở 400–4000 thấp hơn 1,0–1,5 điểm, đúng hướng của protocol.

### Q4. Vì sao blur chỉ giúp ở 100 nhãn?
**Trả lời**: Blur mô phỏng ảnh web mờ, đúng phân bố test. Với 100 nhãn, mô hình chưa đủ dữ liệu để tự học bất biến này; với 400 nhãn, nó đã học được từ nhãn nên blur thêm không còn tác dụng.

### Q5. Vì sao không augment mạnh ở nhãn có nhãn?
**Trả lời**: Đã thử và đã bỏ. Làm méo nhãn có nhãn khiến ngưỡng mất ổn định: ba seed cho 14,9 / 54,2 / 18,7, tức có lần sụp gần mức đoán mò. Vì kết quả không ổn định nên em không báo cáo nhánh này trong paper; nhánh có nhãn vẫn là mỏ neo calibration.

### Q6. Vì sao phải chạy 3 seed?
**Trả lời**: Đã chạy 3 seed (5, 6, 7). Ở 100 nhãn, độ lệch giữa seed là 2,2 điểm — lớn hơn std 1,1 của paper. Vì vậy mọi số báo cáo là mean ± std, và blur chỉ dám kết luận là cải thiện nhỏ (+1,3).

### Q7. Mô hình sai nhiều nhất ở lớp nào?
**Trả lời**: Fear. Recall chỉ 45,0 ở 100 nhãn và 60,4 ở 4000 nhãn — vẫn thấp nhất ở mọi budget. Lỗi tập trung giữa fear, sadness và neutral vì ba lớp chia sẻ khẩu hình na ná nhau, và fear có ít ảnh có nhãn nhất.

### Q8. Điểm mạnh và điểm yếu của phương pháp?
**Trả lời**: Mạnh: rẻ (không cần teacher ngoài), tận dụng mẫu bị loại, thích nghi lớp hiếm. Yếu: phụ thuộc vào chất lượng confidence trên tập nhãn; nếu tập nhãn quá nhỏ hoặc bị augment mạnh, ngưỡng mất ổn định; backbone và protocol còn cũ so với 2026.

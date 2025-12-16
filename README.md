---
title: Vietnamese Text Summarizer
emoji: 🤖
colorFrom: blue
colorTo: purple
sdk: gradio
sdk_version: 6.1.0
app_file: app.py
pinned: false
license: mit
---

# 🇻🇳 Vietnamese Text Summarizer

Hệ thống tóm tắt văn bản tiếng Việt sử dụng hai phương pháp: **Extractive** và **Abstractive**.

## 🚀 Tính năng

- **Extractive Summarization**: Trích xuất các câu quan trọng từ văn bản gốc
- **Abstractive Summarization**: Tạo tóm tắt mới bằng mô hình Transformer với PhoBERT
- **Đánh giá tự động**: Tính toán BLEU và ROUGE scores
- **So sánh trực quan**: Biểu đồ so sánh chất lượng giữa hai phương pháp

## 🎯 Cách sử dụng

1. **Nhập văn bản** tiếng Việt cần tóm tắt
2. **Chọn phương pháp**
3. **So sánh kết quả** với tóm tắt gốc (nếu có)
4. **Xem biểu đồ** đánh giá tự động

## 📁 Cấu trúc project
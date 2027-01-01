---
name: awing-call-prep
description: Chuẩn bị trước buổi gặp / cuộc gọi với khách từ dữ liệu CRM Awing — deal, khách hàng, người liên hệ, lịch sử lịch hẹn — và đề xuất mục tiêu buổi gặp, câu hỏi nên hỏi theo Stage, điều cần mang theo. Dùng khi người dùng nói "chuẩn bị gặp khách X", "mai gặp X cần biết gì", "prep cuộc gọi", hoặc khi có tin nhắc "sắp tới lịch hẹn".
---

# Chuẩn bị buổi gặp khách

Chỉ đọc. Một trang ngắn, đọc trong 1 phút trước khi vào họp.

## Xác định buổi gặp
- Từ tin nhắc tự động (có `Activity rec…`) hoặc `activity_list(requester)` lịch sắp tới.
- Hoặc người dùng nói tên khách/deal: `crm_lookup(kind="deal")` / `crm_lookup(kind="client")`.
- Không xác định được: hỏi một câu "gặp khách nào, lúc nào?".

## Lấy dữ liệu
- Deal: `base_record_read(table="deal_management", mode="get", requester=…, field_names=["Deal Name","Stage","Deal Value (VND)","Expected Close Date","Deal Information","Comments","Client Name","Contact","Proposals","Contract","PIC (Person)"])` — đọc 500 ký tự gần nhất của `Comments`.
- Khách: `base_record_relations(requester=…)` từ Client (các deal khác, hợp đồng cũ — trong phạm vi role của người hỏi) nếu deal có `Client Name`.
- Người liên hệ: `crm_lookup(kind="contact")` — họ tên, chức vụ. Người tham dự chưa có trong CRM: đánh dấu "mới".
- Lịch sử: `activity_list(deal=…, from_date=<180 ngày trước>)`.
Không có dữ liệu ở phần nào thì ghi "CRM chưa có", không bịa.

## Bản chuẩn bị (trả lời)
1. **Tóm tắt khách & deal** (3 dòng): khách, deal, Stage, giá trị/ngày chốt nếu có.
2. **Đã có gì**: các lần gặp trước, đã thống nhất gì (từ mô tả lịch / Comments).
3. **Ai tham dự**: tên, chức vụ, điều họ có thể quan tâm.
4. **Kế hoạch buổi gặp**, theo Stage:
   - **Mục tiêu**: điều phải đạt sau buổi gặp (ví dụ MEETING → hiểu nhu cầu và ngân sách; CONSULTING → chốt phạm vi để gửi proposal; OPPORTUNITY → xử lý vướng mắc, chốt ngày ký).
   - **3–5 câu hỏi** nên hỏi (ưu tiên câu còn bỏ ngỏ từ lần trước).
   - **Vướng mắc có thể gặp** và cách trả lời ngắn.
   - **Mang theo**: tài liệu đã hứa, proposal, case study.
5. Đề nghị sau buổi gặp: "Gặp xong nhắn mình kết quả để ghi CRM" (skill `awing-call-summary`).

---
_Phỏng theo skill `crm-hygiene-check` / `call-summary` / `deal-review` / `deal-advance-gap` / `call-prep` của anthropics/knowledge-work-plugins (plugin sales), Apache License 2.0. Đã viết lại cho CRM Lark Base của Awing (bỏ phần email, transcript, calendar; dùng tool awing-base)._

---
name: awing-deal-next-step
description: Xem sức khỏe một deal và còn thiếu gì để lên bước tiếp theo theo thang Stage của Awing (NEW → CLIENT QUALIFIED → CONTACT QUALIFIED → MEETING → CONSULTING → OPPORTUNITY → SUCCESS → WON), kèm việc cần làm và đề xuất cập nhật. Dùng khi người dùng hỏi "deal X thế nào", "deal X còn thiếu gì", "làm sao đẩy deal X", "deal X có nên chuyển bước không".
---

# Deal: đang ở đâu, thiếu gì để đi tiếp

Chỉ đọc. Thay đổi đi qua bản xem trước.

## Lấy dữ liệu
1. `crm_lookup(kind="deal", query=…)` → chọn đúng deal (trùng tên thì hỏi bằng `[[NUT: …]]`).
2. `base_record_read(table="deal_management", mode="get", record_id=…, requester=…, field_names=[…các cột dưới đây…])`: Stage, Status, `Yêu cầu chuyển bước`, `Deal Value (VND)`, `Expected Close Date`, `Modified Date`, `Deal Age (ngày)`, `Số lần trễ Deadline`, `Rủi ro`, `Client Name`, `Brand Name`, `Contact`, `Proposals`, `Contract`, `PIC (Person)`, `Deal Information`.
3. `activity_list(requester, deal=<record_id>, from_date=<90 ngày trước>)` cho lịch sử và lịch sắp tới.

## Điều kiện đi tiếp (mặc định suy từ tên Stage — nói rõ đây là mặc định nếu người dùng hỏi)

| Từ Stage | Cần có để lên bước sau |
|---|---|
| NEW | Gắn `Client Name` (và Brand nếu có) → CLIENT QUALIFIED |
| CLIENT QUALIFIED | Có `Contact` đúng người quyết định / phụ trách → CONTACT QUALIFIED |
| CONTACT QUALIFIED | Có lịch Meeting đã đặt hoặc đã gặp → MEETING |
| MEETING | Buổi gặp đã xong (Completed) và đã ghi nhu cầu khách (`Deal Information`/mô tả) → CONSULTING |
| CONSULTING | Gắn `Proposals`, có `Deal Value (VND)` và `Expected Close Date` → OPPORTUNITY |
| OPPORTUNITY | Khách đồng ý phương án (có bằng chứng trong lịch/ghi chú) → SUCCESS |
| SUCCESS | Gắn `Contract` / có doanh số Actual → WON |

## Đánh giá
- **Thực tế vs CRM**: Stage có đi trước dữ liệu không (ví dụ OPPORTUNITY mà chưa có Proposal).
- **Tín hiệu xấu**: `Modified Date` > 14 ngày; không có lịch chưa xong; `Rủi ro` có cảnh báo; ngày chốt đã qua hoặc trống; `Số lần trễ Deadline` ≥ 2; chưa có Contact.
- **Tín hiệu tốt**: có lịch gần đây đã xong; có lịch tiếp theo; nhiều người liên hệ; đủ Proposal/giá trị/ngày chốt.
- Kết luận một dòng: 🟢 đang đi đúng / 🟡 cần chú ý / 🔴 có nguy cơ, kèm lý do bằng dữ liệu.

## Trả lời
1. Câu đầu: "Deal X đang ở <Stage>, <màu>: <lý do chính>. Để lên <Stage sau> còn thiếu: …"
2. Bảng thiếu gì: việc, ai làm (mình / khách), bằng chứng.
3. **Một việc nên làm ngay** (mở khóa nhiều nhất).
4. Đề xuất cập nhật (chỉ khi có bằng chứng): đặt lịch tiếp theo (`activity_upsert`), điền ngày chốt / giá trị, ghi `Yêu cầu chuyển bước` (**không** ghi thẳng `Stage`) bằng `base_record_mutate` `dry_run:true`. Kết thúc `[[NUT: Xác nhận | Sửa | Huỷ]]`.

Thiếu dữ liệu (không có lịch, không có ghi chú) thì nói "chưa có dữ liệu", không đoán.

---
_Phỏng theo skill `crm-hygiene-check` / `call-summary` / `deal-review` / `deal-advance-gap` / `call-prep` của anthropics/knowledge-work-plugins (plugin sales), Apache License 2.0. Đã viết lại cho CRM Lark Base của Awing (bỏ phần email, transcript, calendar; dùng tool awing-base)._

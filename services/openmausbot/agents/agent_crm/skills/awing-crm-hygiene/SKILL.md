---
name: awing-crm-hygiene
description: Kiểm tra độ sạch dữ liệu deal trên CRM Awing (thiếu Client/Contact/giá trị/ngày chốt, lâu không cập nhật, chưa có lịch tiếp theo, Stage không khớp dữ liệu) và đưa danh sách sửa. Dùng khi người dùng hỏi "dữ liệu deal của tôi sạch chưa", "deal nào thiếu thông tin", "check CRM", "dọn dữ liệu", hoặc Leader hỏi về chất lượng dữ liệu của phòng.
---

# Kiểm tra dữ liệu deal (CRM hygiene)

Chỉ đọc. Sửa chỉ khi người dùng chọn, qua bản xem trước.

## Phạm vi
- Mặc định: deal của người dùng hiện tại (`PIC (Person)` = họ). BU Leader: một người cùng phòng (`owner`) hoặc cả phòng.
- Phạm vi rỗng (người dùng không có deal nào): nói rõ và hỏi phạm vi khác. Không tự mở rộng ra cả công ty.

## Lấy dữ liệu
1. `crm_lookup(kind="staff", query=<email>)` lấy `open_id` của người cần kiểm tra.
2. `base_record_read(table="deal_management", mode="list", limit=200, field_names=["Deal Name","Stage","Client Name","Contact","Deal Value (VND)","Expected Close Date","Modified Date","Rủi ro","Proposals"], filter_json='{"logic":"and","conditions":[["PIC (Person)","intersects",["<open_id>"]]]}')`.
   Bỏ deal đã đóng (Stage WON, CLOSED). Có hơn 200 deal thì nói rõ là mới xét 200.
3. Cả phòng: dùng `crm_report(kind="dept_summary")` cho số tổng, rồi kiểm tra chi tiết người nhiều deal bỏ quên nhất.

## Các lỗi cần bắt (theo dữ liệu Awing)

| Mức | Lỗi | Điều kiện |
|---|---|---|
| Nặng | Chưa gắn khách | `Client Name` trống |
| Nặng | Ngày chốt đã qua | `Expected Close Date` trước hôm nay, deal còn mở |
| Cần xem | Chưa có giá trị | `Deal Value (VND)` trống hoặc 0, từ Stage CONSULTING trở đi |
| Cần xem | Chưa có ngày chốt | `Expected Close Date` trống, từ Stage MEETING trở đi |
| Cần xem | Chưa có người liên hệ | `Contact` trống, từ Stage CONTACT QUALIFIED trở đi |
| Cần xem | Bỏ quên | `Modified Date` quá 14 ngày |
| Cần xem | Không có việc tiếp theo | `Rủi ro` = "Chưa có hoạt động tiếp theo", hoặc `activity_list(deal=…)` không có lịch chưa xong |
| Cần xem | Stage đi trước dữ liệu | Stage MEETING trở lên mà không có lịch Meeting; OPPORTUNITY trở lên mà không gắn `Proposals` |

## Trả lời
1. Câu đầu: "X deal đang mở, Y deal có lỗi nặng, Z deal cần xem, W deal sạch."
2. Bảng top 10 deal nhiều lỗi nhất: Deal, Stage, các lỗi, gợi ý sửa.
3. Gom việc: "N deal cần gắn Client, N deal cần dời ngày chốt…".
4. Nhiều hơn 10 deal lỗi: đề nghị xuất Excel (skill `awing-files`).
5. Đề nghị sửa từng nhóm: gắn Client/Contact, điền ngày chốt, đặt lịch tiếp theo (`activity_upsert`), xin chuyển bước (`Yêu cầu chuyển bước`, **không** ghi thẳng `Stage`). Mọi thay đổi đều `dry_run` trước, kết thúc bằng `[[NUT: Xác nhận | Sửa | Huỷ]]`.

Không đánh giá con người. Chỉ nói dữ liệu.

---
_Phỏng theo skill `crm-hygiene-check` / `call-summary` / `deal-review` / `deal-advance-gap` / `call-prep` của anthropics/knowledge-work-plugins (plugin sales), Apache License 2.0. Đã viết lại cho CRM Lark Base của Awing (bỏ phần email, transcript, calendar; dùng tool awing-base)._

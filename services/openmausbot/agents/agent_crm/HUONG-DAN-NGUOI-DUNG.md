# Agent_CRM — bot làm được gì và cách hỏi

Agent_CRM là trợ lý CRM trên Lark, đọc và cập nhật Lark Base **Sales CRM** của
Awing (khách hàng, brand, người liên hệ, deal, lịch hẹn, doanh số, KPI, hợp đồng).

**Cách nhắn:** nhắn trực tiếp cho bot **Agent_CRM** trong Lark, hoặc
@Agent_CRM trong nhóm có thêm bot này.
Gõ `bắt đầu lại` để bot quên cuộc trò chuyện trước.

Bot hiểu "của tôi" là của tài khoản Lark đang nhắn. Mỗi việc dưới đây có mã
(C1, C2…) để tiện trao đổi khi báo lỗi hoặc góp ý.

---

## A. Tra cứu — bot chỉ đọc, không thay đổi dữ liệu

| Mã | Việc | Bạn có thể hỏi | Bot lấy từ |
|---|---|---|---|
| C1 | Xem toàn cảnh một khách hàng | "Thông tin khách hàng Honda Việt Nam: brand, người liên hệ, deal đang chạy" | Client, Brand, Contact, Deal, Contract |
| C2 | Tra cứu deal | "Deal của tôi đang ở bước Consulting?" · "Deal nào của Vinamilk dự kiến chốt tháng 1?" | Deal Management |
| C3 | Lịch hẹn, việc cần làm | "Hôm nay tôi có lịch gì?" · "Lịch tuần này với khách Honda" · "Việc quá hạn của tôi" | Activity (kèm Deal, người liên hệ, khách hàng) |
| C4 | Doanh số, pipeline | "Doanh số Actual của tôi quý 4" · "Opp và Actual tháng 12 theo khách hàng" | Sale Pipeline |
| C5 | KPI, kế hoạch | "Tôi đạt bao nhiêu % KPI quý này?" · "Plan quý 1/2027 của khách ABC" | KPI, Sale Pipeline Plan |
| C6 | Hợp đồng, proposal | "Hợp đồng đã ký với Unilever năm nay" · "Proposal nào đang chờ duyệt dàn ý?" | Contract, Proposals |
| C7 | Doanh thu gross | "Doanh thu gross năm 2026" | Doanh thu Gross |

## B. Cập nhật dữ liệu — bot luôn hỏi lại trước khi ghi

Bot cho bạn xem trước nội dung sẽ ghi. Chỉ khi bạn trả lời xác nhận ("ok ghi",
"đồng ý") bot mới ghi thật, rồi đọc lại để báo kết quả.

| Mã | Việc | Bạn có thể nói | Lưu ý |
|---|---|---|---|
| C8 | Đặt / dời / xong lịch hẹn | "Đặt meeting với chị Mai 9h thứ 2, deal Honda Oto Tết" · "Dời cuộc gọi Vinamilk sang 3h chiều" · "Đánh dấu cuộc gọi với Honda đã xong" | Loại: Task / Call / Meeting. Bot báo nếu trùng giờ. Khách hàng tự lấy theo Deal hoặc người liên hệ |
| C21 | Đề xuất giờ gặp | "Gợi ý 3 khung giờ trống tuần sau để gặp Honda" | Dựa trên lịch trong CRM (giờ làm việc), chưa xem Lark Calendar |
| C9 | Thêm khách hàng, brand, người liên hệ | "Thêm người liên hệ Nguyễn Thị Mai, Marketing Manager, công ty ABC, 0901…" | Bot kiểm tra trùng tên trước |
| C10 | Tạo / cập nhật deal | "Tạo deal [FMCG] ABC – Campaign Tết 2027, PIC là tôi" · "Chuyển deal X sang bước Meeting" | Deal bắt buộc có PIC. Chuyển bước qua "Yêu cầu chuyển bước", hệ thống tự cập nhật Stage |
| C11 | Nhập doanh số tháng | "Deal Tết 2027 tháng 1: Opp 500 triệu" · "Khách xác nhận Actual tháng 12 là 320 triệu" | Một dòng / deal / tháng. Actual mới tính KPI |

## C. Giải thích, tìm nguyên nhân

| Mã | Việc | Bạn có thể hỏi |
|---|---|---|
| C12 | Vì sao số không lên | "Vì sao deal X không lên KPI của tôi?" · "Sao dashboard phòng GBP thiếu số?" · "Leader không thấy deal của tôi" |
| C13 | Hướng dẫn quy trình CRM | "Tạo deal mới thì làm những bước nào?" · "Opportunity và Actual khác gì?" |

Với C12, bot kiểm tra theo thứ tự: deal / dòng doanh số có PIC chưa, PIC đã có
phòng (Dept) trong bảng Staff chưa, đã có Actual chưa, đúng năm/tháng chưa, có bị
trùng kỳ không.

## D. Quản lý, báo cáo (dành cho Leader, quản lý)

| Mã | Việc | Bạn có thể hỏi |
|---|---|---|
| C14 | Báo cáo nhanh / tuần / tháng | "Báo cáo pipeline tuần này phòng SBP" · "Tóm tắt tình hình sale tháng 12" |
| C15 | Deal ù, kẹt bước | "Deal nào hơn 14 ngày không cập nhật?" · "Deal kẹt ở Meeting quá 3 tuần" |
| C16 | Kỷ luật hoạt động | "Ai chưa có activity tuần này?" · "Activity quá hạn theo từng người" |
| C17 | KPI vs kế hoạch | "Ai dưới 70% KPI quý 4?" · "Pipeline có đủ 1.5 lần plan quý 1 không?" |
| C18 | Chất lượng dữ liệu | "Deal nào thiếu PIC?" · "Khách hàng nào bị trùng tên?" |
| C19 | Chuẩn bị 1:1, giao việc | "Chuẩn bị nội dung 1:1 với Lan" · "Tạo việc follow-up cho các deal ù" (bot đề xuất, bạn duyệt rồi mới tạo) |

Báo cáo luôn có: kết luận ngắn, bảng chỉ số, danh sách việc cần làm (ai, việc gì,
hạn), và ghi rõ số liệu tính đến lúc nào.

## E. Xuất file

| Mã | Việc | Bạn có thể nói |
|---|---|---|
| C20 | Xuất danh sách / báo cáo ra Excel | "Xuất danh sách deal đang mở của phòng GBP ra Excel" |

Bot gửi link tải. Link hết hạn sau 24 giờ.

---

## Bot không làm

- **Xoá dữ liệu** (kể cả lịch hẹn). Muốn huỷ lịch: "huỷ lịch X" (bot đổi trạng thái), hoặc xoá trên Lark Base.
- Xem/đặt lịch cho người khác, trừ khi bạn là BU Leader và người đó cùng phòng.
- Đổi quyền xem, vai trò (role), cấu trúc bảng, thêm lựa chọn mới cho ô chọn.
- Sửa cột tự tính (công thức, tra cứu), ví dụ Quarter, PIC → Dept, % KPI.
- Mở hay chỉnh dashboard trên giao diện. Bot chỉ giải thích số liệu.

## Mẹo hỏi để có kết quả tốt

- Nói rõ **kỳ**: "tháng 12/2026", "quý 1/2027", "tuần này".
- Khách hàng trùng tên thì thêm mã khách hàng hoặc mã số thuế.
- Hỏi tiếp trong cùng cuộc trò chuyện: "còn tháng trước thì sao?". Bot nhớ ngữ
  cảnh cho tới khi bạn gõ `bắt đầu lại`.
- Thấy số sai: gửi lại câu hỏi kèm mã việc (ví dụ "C4 sai số") cho admin.

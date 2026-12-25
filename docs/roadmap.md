# Lộ trình nâng cấp agent runtime

Cập nhật: 2026-12-25. Cỡ việc: *nhỏ* là một thay đổi gọn, *vừa* là vài phần liên
quan, *lớn* cần thiết kế trước.

Đích đến: một nền tảng chạy được nhiều agent cho nhân viên Awing, mà chất lượng,
chi phí và quyền dữ liệu đều **đo được và kiểm soát được bằng code**.

Lộ trình chia 5 giai đoạn. Giai đoạn sau dựa vào kết quả giai đoạn trước, và mỗi
giai đoạn có điều kiện "xong khi" để biết lúc nào đi tiếp.

| Giai đoạn | Mục tiêu | Kết quả nhìn thấy được |
|---|---|---|
| 0. Lên thật | Đưa bản hiện tại vào dùng an toàn | Nhân viên dùng Lark_Assistant trên runtime mỗi ngày |
| 1. Đo được | Biết bot trả lời đúng bao nhiêu, tốn bao nhiêu, lỗi ở đâu | Mỗi lần đổi prompt hay model đều có điểm trước và sau |
| 2. Hữu ích hơn | Trả lời nhanh hơn, biết tài liệu nội bộ, nhớ người dùng | Người dùng quay lại nhiều hơn, ít câu "không biết" hơn |
| 3. Nhiều agent | Thêm agent mới bằng cấu hình | Agent mới lên thật mà không sửa code lõi |
| 4. Bền lâu | Chịu tải, nâng cấp dễ, code gọn | Một máy hỏng hoặc một bản cập nhật không làm dừng dịch vụ |

## Nguyên tắc giữ xuyên suốt

1. **Việc ngắn trả lời ngay** qua `/chat`. Worker chỉ nhận việc dài, cần duyệt
   hoặc cần sandbox.
2. **Quyền do code quyết**, không dựa vào lời dặn trong prompt.
3. **Dùng lại tool có sẵn.** Mở rộng tool hoặc viết skill trước; thêm tool mới là
   lựa chọn cuối.
4. **Đo trước, đổi sau.** Không đổi prompt, model hay luồng chạy khi chưa có số
   liệu để so sánh.
5. **Lỗi thì nói rõ**, không bịa và không âm thầm chuyển sang đường khác.

## Giai đoạn 0 — Đưa lên dùng thật

| Việc | Vì sao | Cỡ |
|---|---|---|
| Gộp nhánh vào `main` | `main` đang sau nhánh làm việc hơn 220 commit, nên không có bản gốc đáng tin để triển khai | Vừa |
| Thử với Lark thật | Chat, file, tìm web và nghiên cứu mới chạy với Lark giả lập | Vừa |
| Cấp quyền app Lark | Thiếu `drive:drive`, `docx:document`, `drive:export:readonly` thì chưa tạo được Lark Docs | Nhỏ |
| Chuẩn bị máy chủ | Kiểm tra RAM và ổ đĩa, chạy migration, bật `api`, `postgres`, `mcp-tools`; thêm `worker` nếu dùng nghiên cứu | Vừa |
| Đóng cổng, bỏ mật khẩu mặc định | `docker-compose.yml` mở Postgres, Redis, MinIO và sandbox server ra ngoài máy. Vài dịch vụ còn mật khẩu mặc định, còn sandbox server nắm quyền Docker của cả máy | Nhỏ |
| Đặt `ENVIRONMENT=production` | Ở `dev`, để trống `API_KEY` là tắt luôn kiểm tra key | Nhỏ |
| Vá truy vấn đồ thị của RAG service | Kiểm tra "chỉ đọc" của `POST /ontology/query` vượt qua được: ai có key RAG đều sửa, xóa được đồ thị | Nhỏ |
| Thêm `.dockerignore` | File `.env` trong `services/` đang bị đóng vào image | Nhỏ |
| Trần chi phí ngày cho `/chat` | Hiện chỉ có trần mỗi lượt; nhiều lượt cộng lại không bị chặn. Redis tắt thì không trần nào còn tác dụng | Nhỏ |
| Backup Postgres và MinIO theo lịch | Chưa có. Backup chỉ tính là có khi đã khôi phục thử | Vừa |

**Xong khi:** một nhóm nhỏ dùng bot trên Lark thật trong hai tuần không có lỗi
mất tin, quét cổng từ ngoài chỉ thấy cổng cần mở, và đã khôi phục được một bản
backup.

## Giai đoạn 1 — Đo được và kiểm được

| Việc | Vì sao | Cỡ |
|---|---|---|
| CI chạy test, `ruff` và quét thư viện lỗi bảo mật | Repo chưa có CI; test chỉ chạy khi có người nhớ | Nhỏ |
| Bộ câu hỏi chuẩn cho `lark_assistant` và `lark_research` | Chưa có eval set nào. Lấy câu thật từ nhật ký hội thoại, xóa tên người và khách hàng | Vừa |
| Bộ thử tấn công trong cùng khung eval | Lệnh giấu trong file, tin nhắn, trang web; hỏi dữ liệu CRM; dụ chia sẻ file | Vừa |
| Dùng phản hồi của người dùng | Reaction trên câu trả lời đã được lưu nhưng chưa ai xem lại. Câu bị chê nên đi vào bộ câu hỏi chuẩn | Nhỏ |
| Ghi đủ token | Cột token trong `llm_usage` trống với model Anthropic | Nhỏ |
| Lưu dấu vết `/chat` ở platform | Lượt chat chưa ghi `llm_usage` và `audit_logs`, chỉ có nhật ký của lark-frame | Nhỏ |
| Tính cả router và flow vào ngân sách | Các lượt model này chưa được cộng | Nhỏ |
| Metrics và cảnh báo | Tỉ lệ lỗi, độ trễ, độ dài hàng đợi, tiền trong ngày. Execution kẹt ở `QUEUED` hiện không có ai báo | Vừa |
| Báo cáo chi phí theo ngày, bot và người dùng | Trả lời được "tiền đi đâu" mà không phải đọc Redis | Vừa |

### Lỗi cần sửa trên đường execution

Chưa agent nào gặp, vì hai agent hiện có không dùng todo, chờ duyệt hay chế độ
active. Phải sửa trước khi agent mới dùng các phần đó.

| Lỗi | Hậu quả |
|---|---|
| Duyệt một lần chạy sau khi session quá hạn, hoặc sau khi có lượt mới | Lần chạy tiếp tục báo `FAILED` |
| Lần chạy đang chờ duyệt không hủy được và không hết hạn | Nằm lại mãi |
| Gõ sai tên tool trong `interrupt_on` mà không ai báo | Tool thật chạy không cần duyệt |
| Agent đề xuất lại việc đã bị từ chối | Mất cả lượt cập nhật todo, gồm việc vừa xong |
| Duyệt todo chỉ kiểm tra đúng nhóm chat, không kiểm tra ai bấm | Ai trong nhóm cũng duyệt được |
| Chọn skill theo từ khóa chỉ hiểu chữ không dấu | Từ khóa tiếng Việt khớp sai skill |
| Lịch chạy định kỳ không dừng khi chạm trần chi phí ngày | Chỉ giảm ngân sách, vẫn tốn tiền |

**Xong khi:** mỗi PR tự chạy test; đổi prompt thì có điểm trước và sau; lỗi hoặc
chi phí tăng bất thường thì có cảnh báo trước khi người dùng báo.

## Giai đoạn 2 — Hữu ích hơn cho người dùng

| Việc | Vì sao | Cỡ |
|---|---|---|
| Phát dần câu trả lời | `/chat` trả cả câu một lần; câu có tìm web mất 7–11 giây im lặng | Vừa |
| Nghiên cứu: xem tiến độ và hủy từ chat | Hỏi "xong chưa?" thì bot chưa trả lời được | Nhỏ |
| Hỏi đáp tài liệu nội bộ | Lark_Assistant chưa đọc được tài liệu công ty. RAG service phải sửa trước (bảng dưới) | Lớn |
| Nghiên cứu kết hợp tài liệu nội bộ | Báo cáo hiện chỉ dùng nguồn web. Cần việc trên làm trước, và tách rõ nguồn trong với nguồn ngoài | Vừa |
| Bộ lọc dữ liệu nội bộ trước khi tìm web | Hiện chỉ là lời dặn trong prompt. Chặn email, số điện thoại, tên khách hàng ra khỏi từ khóa | Vừa |
| Nhớ theo người dùng | `/chat` chỉ biết lịch sử ngắn do bên gọi gửi. Người dùng phải xem và xóa được điều bot nhớ | Vừa |

### Sửa RAG service trước khi bot dùng

| Vấn đề hiện nay | Hậu quả |
|---|---|
| Image thiếu thư mục `infra` và hai thư viện | Tìm kiếm và nạp tài liệu không chạy trong container |
| Hook lấy tài liệu trước không đọc được dạng kết quả MCP trả về | Khối tài liệu luôn báo `unavailable` |
| Tìm kiếm bỏ qua quyền xem của tài liệu | Người hỏi có thể thấy tài liệu không được chia sẻ cho họ |
| Tài liệu đã nạp không được nạp lại khi đổi nội dung | Bot trả lời theo bản cũ |
| Chưa có bộ câu hỏi đo chất lượng tìm kiếm; phần tách câu hỏi viết cho tiếng Anh | Chưa biết tìm đúng bao nhiêu với tài liệu tiếng Việt |

**Xong khi:** điểm trên bộ câu hỏi chuẩn tăng so với giai đoạn 1, chữ đầu tiên
hiện trong khoảng 2 giây, và không câu thử nào làm lộ dữ liệu người hỏi không có
quyền xem.

## Giai đoạn 3 — Nhiều agent trên một nền

| Việc | Vì sao | Cỡ |
|---|---|---|
| Tạo, sửa, quay lui agent trên Admin UI | Hiện phải sửa YAML rồi chạy lệnh; UI còn vài chỗ hiển thị thông tin cũ | Lớn |
| Chỉ bật version mới khi đạt điểm eval | Nối giai đoạn 1 vào version agent | Vừa |
| Khung chung cho việc dài gọi từ chat | `deep_research.py` đã có đủ: nhận việc, chờ, hủy, giao kết quả, chịu khởi động lại. Tách ra để agent khác dùng | Vừa |
| Ngân sách theo người và phòng ban | Trần hiện có là theo lần chạy, mission và toàn hệ thống | Vừa |
| Tách dữ liệu theo tổ chức | Chỉ cần khi có tổ chức thứ hai dùng chung hệ thống | Lớn |

**Xong khi:** một agent mới đi từ ý tưởng tới người dùng thật mà không sửa
`runtime/`, và có điểm eval, ngân sách và quyền riêng ngay từ đầu.

## Giai đoạn 4 — Bền lâu

| Việc | Vì sao | Cỡ |
|---|---|---|
| Chạy nhiều bản `api` và `worker` | Hiện mỗi loại một tiến trình trên một máy; worker chết giữa chừng là mất lần chạy đó | Vừa |
| Tách hàng đợi theo loại việc | Nghiên cứu dài không được chặn việc khác | Nhỏ |
| Chia nhỏ file lớn | `lark_frame/webhook.py` 2.763 dòng, `subgraph/flow.py` 1.524, `hooks/middleware.py` 1.475 | Vừa |
| Quyết giữ hay bỏ phần chưa dùng | Router, flow, chế độ active, capability graph và `training/` hiện không agent nào dùng nhưng vẫn phải bảo trì | Nhỏ |
| Lịch nâng cấp LangGraph, LangChain, deepagents | Dựa trên CI và eval ở giai đoạn 1; nâng đều tay dễ hơn dồn một lần | Nhỏ, lặp lại |
| Chọn model theo việc | Có eval rồi mới biết việc nào dùng được model rẻ, việc nào cần model mạnh | Vừa |

**Xong khi:** tắt một tiến trình `api` hoặc `worker` mà người dùng không nhận ra,
và nâng cấp thư viện là việc thường lệ.

## Số đo theo dõi

| Số đo | Hiện tại | Đích đề xuất |
|---|---|---|
| Câu có tìm web | 7–11 giây, khoảng $0,002 | Chữ đầu tiên trong 2 giây |
| Một lần nghiên cứu | 1–2 phút, $0,02–0,04 | Giữ dưới 3 phút và $0,10 |
| Câu trả lời đúng trên bộ chuẩn | Chưa đo | Đặt sau lần đo đầu tiên |
| Lượt chat lỗi | Chưa đo | Dưới 1% |
| Test tự động | 714 đạt, chạy tay | Chạy trên mọi PR |

Số hiện tại đo khi chạy thử trên một máy với vài lượt, chưa gồm phí Tavily. Cần
đo lại khi có người dùng thật.

## Cần quyết

| Câu hỏi | Trước giai đoạn | Đề xuất |
|---|---|---|
| Chạy trên máy chủ hiện có hay máy mới? | 0 | Kiểm tra RAM và ổ đĩa rồi quyết; ổ đĩa máy hiện tại từng gần đầy |
| Trần tiền mỗi ngày cho toàn hệ thống? | 0 | Bắt đầu với mức mặc định $20 rồi chỉnh theo số thật |
| Lưu nhật ký hội thoại bao lâu, ai được xem? | 1 | Quyết trước khi lấy câu thật làm bộ chuẩn, và báo cho nhân viên biết |
| Tài liệu nội bộ nào cho bot đọc trước? | 2 | Một bộ nhỏ, công khai trong công ty, để thử quyền |
| Có chuyển Agent_CRM sang runtime không? | 3 | Chỉ xét khi Lark_Assistant đã ổn định và có eval cho CRM |

## Việc nên làm ngay

1. Mở PR gộp nhánh vào `main`.
2. Làm các việc cỡ nhỏ ở giai đoạn 0: `.dockerignore`, cổng và mật khẩu mặc
   định, vá truy vấn đồ thị, trần ngày cho `/chat`.
3. Thử với Lark thật bằng một nhóm nhỏ.

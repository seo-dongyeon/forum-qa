// 상세 화면: 답변(댓글) 등록
// 흐름: 폼 submit → POST /api/posts/<id>/comments → 받은 댓글을 목록 끝에 붙이고 개수·배지 갱신
const form = document.getElementById("cform");
const msg = document.getElementById("c-msg");
const list = document.getElementById("c-list");

form.addEventListener("submit", async (e) => {
  e.preventDefault(); // 기본 동작(페이지 이동) 막고 fetch로 보낸다
  const button = form.querySelector("button[type=submit]");
  msg.textContent = "";
  button.disabled = true;
  try {
    const comment = await postJSON(`/api/posts/${form.dataset.postId}/comments`, {
      author: form.elements.author.value,
      body: form.elements.body.value,
    });
    appendComment(comment);
    form.elements.body.value = ""; // 닉네임은 남겨 두면 연속으로 쓰기 편하다
  } catch (err) {
    msg.textContent = err.message;
  } finally {
    button.disabled = false;
  }
});

function appendComment(c) {
  document.getElementById("c-empty")?.remove();

  // 사용자 입력은 innerHTML이 아니라 textContent로 넣어야 <script> 같은 문자열이 실행되지 않는다(XSS 방지)
  const card = document.createElement("div");
  card.className = "card cmt";
  const who = document.createElement("b");
  who.textContent = c.author;
  const when = document.createElement("span");
  when.className = "meta";
  when.textContent = formatDate(c.created_at);
  const text = document.createElement("p");
  text.textContent = c.body;
  card.append(who, " ", when, text);
  list.append(card);

  const count = document.getElementById("c-count");
  count.textContent = Number(count.textContent) + 1;
  const badge = document.querySelector("#p-badge .badge.wait");
  if (badge) {
    badge.className = "badge done";
    badge.textContent = "답변완료";
  }
}

// '2026-12-10 14:30:00' → '2026.12.10 14:30' (서버의 date 필터와 같은 모양)
function formatDate(s) {
  return s.slice(0, 16).replaceAll("-", ".");
}

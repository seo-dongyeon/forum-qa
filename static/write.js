// 글쓰기 화면: 새 글 등록
// 흐름: 폼 submit → POST /api/posts → 성공하면 새 글 상세(/posts/<id>)로 이동
const form = document.getElementById("wform");
const msg = document.getElementById("w-msg");

form.addEventListener("submit", async (e) => {
  e.preventDefault();
  const button = document.getElementById("w-submit");
  msg.textContent = "";
  button.disabled = true;
  try {
    // form.title은 폼 자체의 title 속성과 이름이 겹쳐서 form.elements로 꺼낸다
    const post = await postJSON("/api/posts", {
      author: form.elements.author.value,
      title: form.elements.title.value,
      body: form.elements.body.value,
      tags: form.elements.tags.value, // "a, b" 문자열 그대로 보내면 서버가 쪼개고 정리한다
    });
    location.href = `/posts/${post.id}`;
  } catch (err) {
    msg.textContent = err.message;
    button.disabled = false;
  }
});

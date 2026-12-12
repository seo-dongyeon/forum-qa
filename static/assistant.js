// AI 도우미 화면
// 흐름: 질문 submit → POST /api/rag/ask → 답변 말풍선 추가 + 오른쪽 "참고한 게시글" 갱신
//
// 서버 응답 모양 (rag.ask 참고)
//   { answer: "…[#9]…", grounded: true,
//     sources: [{id: 9, title: "…", score: 0.83}],
//     retrieved: [{post_id: 9, chunk_index: 0, score: 0.83, used: true}, …] }
const form = document.getElementById("aform");
const input = document.getElementById("a-in");
const sendButton = document.getElementById("a-send");
const msgs = document.getElementById("msgs");
const refs = document.getElementById("refs");

form.addEventListener("submit", (e) => {
  e.preventDefault();
  ask(input.value);
});

// 예시 질문 칩: 누르면 그 문장으로 바로 질문
document.getElementById("presets").addEventListener("click", (e) => {
  const chip = e.target.closest(".chip");
  if (chip) ask(chip.textContent);
});

async function ask(question) {
  question = question.trim();
  if (!question || sendButton.disabled) return; // 응답 기다리는 중엔 중복 전송 막기
  document.getElementById("a-empty")?.remove();
  input.value = "";
  sendButton.disabled = true;

  addBubble("me", "나", question);
  const typing = document.createElement("div");
  typing.className = "typing";
  typing.textContent = "게시글 검색하고 답변 만드는 중…";
  msgs.append(typing);

  try {
    const res = await postJSON("/api/rag/ask", { question });
    if (res.grounded) {
      addAnswer(res.answer);
    } else {
      addBubble("ai nosig", "AI 도우미", "[근거 없음] " + res.answer);
    }
    renderRefs(res);
  } catch (err) {
    // 501(TODO 미구현), 429(한도 초과), 503(키 없음 등) 모두 서버가 보낸 error 문구를 그대로 보여준다.
    addBubble("ai nosig", "오류", err.message);
  } finally {
    typing.remove();
    sendButton.disabled = false;
    input.focus();
  }
}

// 말풍선 하나. 사용자 입력·모델 출력은 전부 textContent로 넣는다(XSS 방지).
function addBubble(kind, who, text) {
  const box = document.createElement("div");
  box.className = "msg " + kind;
  const label = document.createElement("div");
  label.className = "who";
  label.textContent = who;
  const p = document.createElement("p");
  p.textContent = text;
  box.append(label, p);
  msgs.append(box);
  return box;
}

// 답변 속 "[#9]" 같은 출처 표시를 그 글로 가는 링크 배지로 바꾼다.
// innerHTML에 모델 출력을 넣으면 위험하니, 문자열을 [#숫자] 기준으로 쪼개서 텍스트 노드와 <a>를 번갈아 붙인다.
//   "버퍼 때문이야 [#9] 그래서" → split → ["버퍼 때문이야 ", "9", " 그래서"]
//   (정규식에 괄호 그룹이 있으면 split 결과에 그 그룹(숫자)도 끼어 들어온다: 홀수 칸 = 글 번호)
function addAnswer(answer) {
  const box = addBubble("ai", "AI 도우미", "");
  const p = box.querySelector("p");
  answer.split(/\[#0*(\d+)\]/).forEach((part, i) => {
    if (i % 2 === 0) {
      p.append(part);
    } else {
      const a = document.createElement("a");
      a.className = "cite";
      a.href = `/posts/${part}`;
      a.textContent = "#" + part.padStart(3, "0");
      p.append(a);
    }
  });
}

function renderRefs(res) {
  refs.replaceChildren();
  if (!res.sources.length) {
    const best = res.retrieved[0];
    const note = document.createElement("p");
    note.className = "meta";
    note.style.margin = "0";
    if (!best) note.textContent = "검색할 글이 없어.";
    else if (!best.used) note.textContent = `가장 가까운 글도 유사도 ${best.score.toFixed(2)}라 기준에 못 미쳤어.`;
    else note.textContent = "글은 찾았지만 질문에 답할 내용이 없었어.";
    refs.append(note);
    return;
  }
  const ol = document.createElement("ol");
  ol.className = "refs";
  for (const s of res.sources) {
    const li = document.createElement("li");
    const a = document.createElement("a");
    a.href = `/posts/${s.id}`;
    const no = document.createElement("span");
    no.className = "no";
    no.textContent = "#" + String(s.id).padStart(3, "0");
    a.append(no, " ", s.title);
    const sc = document.createElement("div");
    sc.className = "sc";
    sc.textContent = `유사도 ${s.score.toFixed(2)}`;
    li.append(a, sc);
    ol.append(li);
  }
  refs.append(ol);
}

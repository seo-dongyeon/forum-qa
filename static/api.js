// 서버 API에 JSON을 POST 하는 공용 함수.
// 성공이면 응답 JSON을 돌려주고, 실패면 서버가 보낸 error 문구로 예외를 던진다.
async function postJSON(url, data) {
  let res;
  try {
    res = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(data),
    });
  } catch (e) {
    throw new Error("서버에 연결하지 못했어. 잠시 뒤 다시 시도해 줘.");
  }
  const body = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(body.error || `요청이 실패했어 (${res.status})`);
  return body;
}

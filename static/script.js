function searchFunction() {
     const input = document.getElementById("searchInput");
     const question = input.value.trim();

    if (question === "") {
        alert("Please enter something...");
        return;
    }

    // Call existing chatbot function
    chatbot(question);

    // Optional: clear input
    input.value = "";
}
function sendCategory(category) {
    fetch("http://127.0.0.1:8000/chat", {
        method: "POST",
        headers: {
            "Content-Type": "application/json",
            "accept": "application/json"
        },
        body: JSON.stringify({
            message: category,
            thread_id: "user1"
        })
    })
    .then(response => response.json())
    .then(data => displayResults(data))
    .catch(error => console.error("Error:", error));
}

function openTan45Menu(question) {

    // 1️⃣ Hide main buttons
    document.getElementById("buttonArea").style.display = "none";

    // 2️⃣ Show sub buttons
    document.getElementById("tan45Menu").style.display = "block";

    // 3️⃣ Call chatbot for summary
    chatbot(question);
}

function goBack() {
    document.getElementById("tan45Menu").style.display = "none";
    document.getElementById("buttonArea").style.display = "block";
}

/* Chat function with streaming */
async function chatbot(question) {

    try {
        const response = await fetch("http://127.0.0.1:8000/chat", {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify({
                query: question
            })
        });

        const reader = response.body.getReader();
        const decoder = new TextDecoder();

        let resultArea = document.getElementById("resultArea");
        resultArea.innerHTML = "";

        const msg = document.createElement("div");
        msg.className = "ai-message";
        resultArea.appendChild(msg);
        
        let fullText = "";

while (true) {
    const { done, value } = await reader.read();
    if (done) break;

    const chunk = decoder.decode(value);
    fullText += chunk;

    msg.innerHTML = marked.parse(fullText);
}

    } catch (error) {
        displayResults({
            message: "Sorry, something went wrong."
        });
    }
}

function displayResults(data) {

    let resultArea = document.getElementById("resultArea");
    let buttonArea = document.getElementById("buttonArea");

    // ❌ Do NOT clear entire container
    resultArea.innerHTML = "";

    // 1️⃣ Show message
    if (data.message) {
        const msg = document.createElement("div");
        msg.className = "ai-message";
        msg.innerText = data.message;
        resultArea.appendChild(msg);
    }

    // 2️⃣ Show buttons (only update button area)
    if (data.buttons && data.buttons.length > 0) {
        buttonArea.innerHTML = "";

        data.buttons.forEach(btn => {
            const button = document.createElement("button");
            button.className = "dynamic-btn";
            button.innerText = btn.label;
            button.onclick = () => sendCategory(btn.value);
            buttonArea.appendChild(button);
        });
    }
}
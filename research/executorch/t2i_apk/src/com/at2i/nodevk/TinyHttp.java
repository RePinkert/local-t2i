package com.at2i.nodevk;

import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.net.InetSocketAddress;
import java.net.ServerSocket;
import java.net.Socket;
import java.nio.charset.StandardCharsets;
import java.util.HashMap;
import java.util.Map;

public class TinyHttp {

    private static final int MAX_BODY_BYTES = 32 * 1024 * 1024;

    public interface Handler {
        Answer handle(Request request);
    }

    public static class Request {
        public String method = "";
        public String path = "";
        public String remoteHost = "";
        public Map<String, String> headers = new HashMap<String, String>();
        public byte[] body = new byte[0];
    }

    public static class Answer {
        public int code = 200;
        public String type = "application/json; charset=utf-8";
        public byte[] body = new byte[0];
        public Map<String, String> headers = new HashMap<String, String>();

        public static Answer json(String text) {
            Answer answer = new Answer();
            answer.body = text.getBytes(StandardCharsets.UTF_8);
            return answer;
        }

        public static Answer jsonError(int code, String message) {
            Answer answer = new Answer();
            answer.code = code;
            answer.body = ("{\"error\":\"" + esc(message) + "\"}").getBytes(StandardCharsets.UTF_8);
            return answer;
        }

        public static Answer html(byte[] page) {
            Answer answer = new Answer();
            answer.type = "text/html; charset=utf-8";
            answer.body = page;
            return answer;
        }

        public static Answer image(byte[] data) {
            Answer answer = new Answer();
            answer.type = "image/png";
            answer.body = data;
            return answer;
        }

        public static Answer empty(int code) {
            Answer answer = new Answer();
            answer.code = code;
            answer.type = "text/plain; charset=utf-8";
            answer.body = new byte[0];
            return answer;
        }

        private static String esc(String s) {
            if (s == null) {
                return "";
            }
            return s.replace("\\", "\\\\").replace("\"", "\\\"").replace("\n", "\\n").replace("\r", "");
        }
    }

    private final ServerSocket socket;
    private final Handler handler;
    private Thread worker;

    public TinyHttp(int port, boolean bindAll, Handler handler) throws IOException {
        this.handler = handler;
        this.socket = new ServerSocket();
        this.socket.setReuseAddress(true);
        String host = bindAll ? "0.0.0.0" : "127.0.0.1";
        this.socket.bind(new InetSocketAddress(host, port));
    }

    public TinyHttp(int startPort, int endPort, boolean bindAll, Handler handler) throws IOException {
        this.handler = handler;
        String host = bindAll ? "0.0.0.0" : "127.0.0.1";
        IOException last = null;
        ServerSocket bound = null;
        for (int p = startPort; p <= endPort; p++) {
            ServerSocket candidate = new ServerSocket();
            try {
                candidate.setReuseAddress(true);
                candidate.bind(new InetSocketAddress(host, p));
                bound = candidate;
                break;
            } catch (IOException e) {
                last = e;
                try {
                    candidate.close();
                } catch (IOException ignored) {
                }
            }
        }
        if (bound == null) {
            throw last != null ? last : new IOException("No free port in range");
        }
        this.socket = bound;
    }

    public int port() {
        return socket.getLocalPort();
    }

    public void start() {
        worker = new Thread(new Runnable() {
            @Override
            public void run() {
                accept();
            }
        });
        worker.setDaemon(true);
        worker.start();
    }

    public void stop() {
        try {
            socket.close();
        } catch (IOException ignored) {
        }
    }

    private void accept() {
        while (!socket.isClosed()) {
            try {
                final Socket client = socket.accept();
                Thread thread = new Thread(new Runnable() {
                    @Override
                    public void run() {
                        serve(client);
                    }
                });
                thread.setDaemon(true);
                thread.start();
            } catch (IOException error) {
                return;
            }
        }
    }

    private static String readLine(InputStream input) throws IOException {
        ByteArrayOutputStream line = new ByteArrayOutputStream();
        int value;
        while ((value = input.read()) >= 0) {
            if (value == '\n') {
                break;
            }
            if (value != '\r') {
                line.write(value);
            }
        }
        if (value < 0 && line.size() == 0) {
            return null;
        }
        return new String(line.toByteArray(), StandardCharsets.UTF_8);
    }

    private static String statusText(int code) {
        if (code == 200) {
            return "OK";
        }
        if (code == 204) {
            return "No Content";
        }
        if (code == 400) {
            return "Bad Request";
        }
        if (code == 401) {
            return "Unauthorized";
        }
        if (code == 403) {
            return "Forbidden";
        }
        if (code == 404) {
            return "Not Found";
        }
        if (code == 409) {
            return "Conflict";
        }
        if (code == 413) {
            return "Payload Too Large";
        }
        return "Error";
    }

    private void writeAnswer(Socket client, Answer answer) throws IOException {
        OutputStream output = client.getOutputStream();
        StringBuilder sb = new StringBuilder(256);
        sb.append("HTTP/1.1 ").append(answer.code).append(' ').append(statusText(answer.code)).append("\r\n");
        sb.append("Content-Type: ").append(answer.type).append("\r\n");
        sb.append("Content-Length: ").append(answer.body.length).append("\r\n");
        sb.append("X-Content-Type-Options: nosniff\r\n");
        sb.append("Cache-Control: no-store\r\n");
        for (Map.Entry<String, String> entry : answer.headers.entrySet()) {
            sb.append(entry.getKey()).append(": ").append(entry.getValue()).append("\r\n");
        }
        sb.append("Connection: close\r\n\r\n");
        output.write(sb.toString().getBytes(StandardCharsets.UTF_8));
        if (answer.body.length > 0) {
            output.write(answer.body);
        }
        output.flush();
    }

    private void serve(Socket client) {
        try {
            client.setSoTimeout(300000);
            client.setSendBufferSize(65536);
            InputStream raw = client.getInputStream();
            Request request = new Request();
            if (client.getInetAddress() != null) {
                request.remoteHost = client.getInetAddress().getHostAddress();
            }
            String line = readLine(raw);
            if (line == null) {
                client.close();
                return;
            }
            String[] parts = line.split(" ");
            if (parts.length >= 2) {
                request.method = parts[0];
                request.path = parts[1];
            }
            String header;
            long length = 0L;
            while ((header = readLine(raw)) != null && !header.isEmpty()) {
                int colon = header.indexOf(':');
                if (colon > 0) {
                    String name = header.substring(0, colon).trim().toLowerCase();
                    String value = header.substring(colon + 1).trim();
                    request.headers.put(name, value);
                    if (name.equals("content-length")) {
                        try {
                            length = Long.parseLong(value);
                        } catch (NumberFormatException error) {
                            length = 0L;
                        }
                    }
                }
            }
            if (length < 0L || length > MAX_BODY_BYTES) {
                writeAnswer(client, Answer.jsonError(413, "请求体超过限制"));
                client.close();
                return;
            }
            if ("OPTIONS".equals(request.method)) {
                Answer empty = Answer.empty(204);
                writeAnswer(client, empty);
                client.close();
                return;
            }
            if (length > 0L) {
                int bodyLen = (int) length;
                byte[] body = new byte[bodyLen];
                int read = 0;
                while (read < bodyLen) {
                    int got = raw.read(body, read, bodyLen - read);
                    if (got < 0) {
                        break;
                    }
                    read += got;
                }
                if (read < bodyLen) {
                    byte[] partial = new byte[read];
                    System.arraycopy(body, 0, partial, 0, read);
                    request.body = partial;
                } else {
                    request.body = body;
                }
            }
            Answer answer = handler.handle(request);
            writeAnswer(client, answer);
            client.close();
        } catch (IOException error) {
            try {
                client.close();
            } catch (IOException ignored) {
            }
        }
    }
}

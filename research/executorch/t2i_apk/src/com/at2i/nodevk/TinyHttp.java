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

    public interface Handler {
        Answer handle(Request request);
    }

    public static class Request {
        public String method = "";
        public String path = "";
        public Map<String, String> headers = new HashMap<>();
        public byte[] body = new byte[0];
    }

    public static class Answer {
        public int code = 200;
        public String type = "application/json";
        public byte[] body = new byte[0];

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

    public TinyHttp(int port, Handler handler) throws IOException {
        this.handler = handler;
        this.socket = new ServerSocket();
        this.socket.setReuseAddress(true);
        this.socket.bind(new InetSocketAddress("0.0.0.0", port));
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

    private void serve(Socket client) {
        try {
            client.setSoTimeout(300000);
            client.setSendBufferSize(65536);
            InputStream raw = client.getInputStream();
            Request request = new Request();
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
            int length = 0;
            while ((header = readLine(raw)) != null && !header.isEmpty()) {
                int colon = header.indexOf(':');
                if (colon > 0) {
                    String name = header.substring(0, colon).trim().toLowerCase();
                    String value = header.substring(colon + 1).trim();
                    request.headers.put(name, value);
                    if (name.equals("content-length")) {
                        try {
                            length = Integer.parseInt(value);
                        } catch (NumberFormatException error) {
                            length = 0;
                        }
                    }
                }
            }
            if (length > 0 && length <= 32 * 1024 * 1024) {
                byte[] body = new byte[length];
                int read = 0;
                while (read < length) {
                    int got = raw.read(body, read, length - read);
                    if (got < 0) {
                        break;
                    }
                    read += got;
                }
                request.body = body;
            }
            Answer answer = handler.handle(request);
            OutputStream output = client.getOutputStream();
            String status = answer.code == 200 ? "OK" : (answer.code == 400 ? "Bad Request" : (answer.code == 404 ? "Not Found" : "Error"));
            output.write(("HTTP/1.1 " + answer.code + " " + status + "\r\n"
                    + "Content-Type: " + answer.type + "\r\n"
                    + "Content-Length: " + answer.body.length + "\r\n"
                    + "Access-Control-Allow-Origin: *\r\n"
                    + "Connection: close\r\n\r\n").getBytes(StandardCharsets.UTF_8));
            output.write(answer.body);
            output.flush();
            client.close();
        } catch (IOException error) {
            try {
                client.close();
            } catch (IOException ignored) {
            }
        }
    }
}

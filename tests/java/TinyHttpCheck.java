import java.io.ByteArrayOutputStream;
import java.io.InputStream;
import java.io.OutputStream;
import java.net.Socket;
import java.nio.charset.StandardCharsets;

public class TinyHttpCheck {

    private static volatile int seen = -1;

    public static void main(String[] args) throws Exception {
        com.at2i.node.TinyHttp server = new com.at2i.node.TinyHttp(0, new com.at2i.node.TinyHttp.Handler() {
            @Override
            public com.at2i.node.TinyHttp.Answer handle(com.at2i.node.TinyHttp.Request request) {
                seen = request.body.length;
                return com.at2i.node.TinyHttp.Answer.json("{\"len\":" + request.body.length + "}");
            }
        });
        server.start();
        int port = server.port();

        byte[] body = withBom("{\"prompt\":\"a lighthouse at dusk\"}".getBytes(StandardCharsets.UTF_8));
        String answer = post(port, body);
        server.stop();

        String expected = "{\"len\":" + body.length + "}";
        if (!expected.equals(answer)) {
            System.out.println("FAIL the server answered " + answer + " but the body was " + body.length + " bytes");
            System.exit(1);
        }
        if (seen != body.length) {
            System.out.println("FAIL the handler saw " + seen + " bytes instead of " + body.length);
            System.exit(1);
        }
        System.out.println("OK the server read " + seen + " bytes including the byte order mark");
    }

    private static byte[] withBom(byte[] body) {
        ByteArrayOutputStream out = new ByteArrayOutputStream();
        out.write(0xef);
        out.write(0xbb);
        out.write(0xbf);
        out.write(body, 0, body.length);
        return out.toByteArray();
    }

    private static String post(int port, byte[] body) throws Exception {
        Socket socket = new Socket("127.0.0.1", port);
        socket.setSoTimeout(30000);
        OutputStream out = socket.getOutputStream();
        String head = "POST /v1/images/generations HTTP/1.1\r\n"
                + "Host: 127.0.0.1\r\n"
                + "Content-Type: application/json\r\n"
                + "Content-Length: " + body.length + "\r\n"
                + "\r\n";
        out.write(head.getBytes(StandardCharsets.UTF_8));
        out.write(body);
        out.flush();
        InputStream input = socket.getInputStream();
        ByteArrayOutputStream all = new ByteArrayOutputStream();
        byte[] chunk = new byte[4096];
        int read;
        while ((read = input.read(chunk)) > 0) {
            all.write(chunk, 0, read);
            String text = new String(all.toByteArray(), StandardCharsets.UTF_8);
            int end = text.indexOf("\r\n\r\n");
            if (end >= 0) {
                String rest = text.substring(end + 4);
                if (rest.endsWith("}")) {
                    socket.close();
                    return rest;
                }
            }
        }
        socket.close();
        return "";
    }
}

package ai.dataspoof.dsml;

/** Any error raised by the DSML native library (invalid input, unfitted model, bad signature, ...). */
public class DsmlException extends RuntimeException {
    public DsmlException(String message) {
        super(message);
    }
}

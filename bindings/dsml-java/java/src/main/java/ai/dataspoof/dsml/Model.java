package ai.dataspoof.dsml;

/**
 * A DSML model (any registered estimator) used from Java.
 *
 * <pre>{@code
 * try (Model m = new Model("RandomForestClassifier", "{\"n_estimators\": 200, \"random_state\": 0}")) {
 *     m.fit(x, y);                         // double[][] x, double[] y
 *     double[] pred = m.predict(x);
 *     m.save("model.dsmf", key);           // signed with HMAC-SHA256 when key != null
 * }
 * }</pre>
 *
 * Instances are thread-safe: predictions run concurrently, and fit takes an exclusive lock.
 * Load the native library with {@code -Djava.library.path=...} or set {@code DSML_JAVA_LIB} to its full path.
 */
public final class Model implements AutoCloseable {
    static {
        String explicit = System.getenv("DSML_JAVA_LIB");
        if (explicit != null && !explicit.isEmpty()) {
            System.load(explicit);
        } else {
            System.loadLibrary("dsml_java");
        }
    }

    private long handle;

    public Model(String estimator) {
        this(estimator, "{}");
    }

    /** @param paramsJson hyper-parameters as a JSON object, e.g. {"max_depth": 6} */
    public Model(String estimator, String paramsJson) {
        this.handle = create(estimator, paramsJson);
    }

    private Model(long handle) {
        this.handle = handle;
    }

    /** Load a DSMF artifact, verifying its HMAC signature when {@code key} is not null. */
    public static Model load(String path, byte[] key) {
        return new Model(load0(path, key));
    }

    /** Names of every available estimator. */
    public static String[] estimators() {
        return estimators0().split(",");
    }

    public Model fit(double[][] x, double[] y) {
        fit(live(), flatten(x), x.length, cols(x), y);
        return this;
    }

    public double[] predict(double[][] x) {
        return predict(live(), flatten(x), x.length, cols(x));
    }

    /** Class probabilities, one row per sample. */
    public double[][] predictProba(double[][] x) {
        double[] flat = predictProba(live(), flatten(x), x.length, cols(x));
        int k = x.length == 0 ? 0 : flat.length / x.length;
        double[][] out = new double[x.length][k];
        for (int i = 0; i < x.length; i++) {
            System.arraycopy(flat, i * k, out[i], 0, k);
        }
        return out;
    }

    public void save(String path, byte[] key) {
        save(live(), path, key);
    }

    /** Model metadata as JSON. */
    public String info() {
        return info(live());
    }

    @Override
    public synchronized void close() {
        if (handle != 0) {
            free(handle);
            handle = 0;
        }
    }

    private synchronized long live() {
        if (handle == 0) {
            throw new DsmlException("model is closed");
        }
        return handle;
    }

    private static int cols(double[][] x) {
        return x.length == 0 ? 0 : x[0].length;
    }

    private static double[] flatten(double[][] x) {
        int c = cols(x);
        double[] flat = new double[x.length * c];
        for (int i = 0; i < x.length; i++) {
            if (x[i].length != c) {
                throw new DsmlException("row " + i + " has " + x[i].length + " values, expected " + c);
            }
            System.arraycopy(x[i], 0, flat, i * c, c);
        }
        return flat;
    }

    private static native long create(String estimator, String paramsJson);
    private static native void fit(long h, double[] x, int rows, int cols, double[] y);
    private static native double[] predict(long h, double[] x, int rows, int cols);
    private static native double[] predictProba(long h, double[] x, int rows, int cols);
    private static native void save(long h, String path, byte[] key);
    private static native long load0(String path, byte[] key);
    private static native String info(long h);
    private static native void free(long h);
    private static native String estimators0();
}

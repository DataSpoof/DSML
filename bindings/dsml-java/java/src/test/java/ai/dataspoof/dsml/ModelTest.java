package ai.dataspoof.dsml;

import java.io.File;
import java.util.Arrays;
import java.util.Random;

/** Plain-Java test (no JUnit needed): `java -cp ... ai.dataspoof.dsml.ModelTest`. Exits non-zero on failure. */
public final class ModelTest {
    static void check(boolean ok, String what) {
        if (!ok) {
            throw new AssertionError(what);
        }
        System.out.println("ok - " + what);
    }

    public static void main(String[] args) throws Exception {
        Random r = new Random(0);
        int n = 400;
        double[][] x = new double[n][3];
        double[] y = new double[n];
        for (int i = 0; i < n; i++) {
            for (int j = 0; j < 3; j++) x[i][j] = r.nextGaussian();
            y[i] = x[i][0] + 0.5 * x[i][1] > 0 ? 1 : 0;
        }
        check(Arrays.asList(Model.estimators()).contains("LogisticRegression"), "estimators listed");
        byte[] key = new byte[32];
        Arrays.fill(key, (byte) 7);
        File f = File.createTempFile("dsml", ".dsmf");
        double[] pred;
        try (Model m = new Model("RandomForestClassifier", "{\"n_estimators\": 30, \"random_state\": 0}")) {
            m.fit(x, y);
            pred = m.predict(x);
            int correct = 0;
            for (int i = 0; i < n; i++) if (pred[i] == y[i]) correct++;
            check(correct > 0.9 * n, "accuracy " + correct + "/" + n);
            double[][] p = m.predictProba(x);
            check(p.length == n && p[0].length == 2 && Math.abs(p[0][0] + p[0][1] - 1) < 1e-9, "probabilities");
            m.save(f.getPath(), key);
            check(m.info().contains("RandomForestClassifier"), "info");
        }
        try (Model back = Model.load(f.getPath(), key)) {
            check(Arrays.equals(back.predict(x), pred), "signed round trip");
        }
        byte[] wrong = new byte[32];
        boolean rejected = false;
        try { Model.load(f.getPath(), wrong).close(); } catch (DsmlException e) { rejected = true; }
        check(rejected, "wrong key rejected");
        boolean bad = false;
        try { new Model("NoSuchModel").close(); } catch (DsmlException e) { bad = true; }
        check(bad, "unknown estimator rejected");
        Model closed = new Model("Ridge");
        closed.close();
        boolean closedErr = false;
        try { closed.predict(x); } catch (DsmlException e) { closedErr = true; }
        check(closedErr, "use after close is an error, not a crash");
        f.delete();
        new File(f.getPath() + ".sig").delete();
    }
}

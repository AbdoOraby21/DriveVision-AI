
import "./DevCredit.css";

const PORTFOLIO_URL = "https://abdo-oraby.myftp.org";

export default function DevCredit() {
  return (
    <div className="dev-credit" dir="ltr">
      <span className="dev-credit__label">
        Designed &amp; Developed by
      </span>

      <a
        href={PORTFOLIO_URL}
        target="_blank"
        rel="noopener noreferrer"
        aria-label="Abdelrahman Oraby — portfolio"
        className="dev-credit__link"
      >
        <span className="dev-credit__name">
          Abdelrahman Oraby
        </span>

        <span className="dev-credit__url">
          abdo-oraby.myftp.org
        </span>
      </a>
    </div>
  );
}
